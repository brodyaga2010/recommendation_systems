import csv
import gzip

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy import sparse

from final.candidates import union_candidates
from final.features import FEATURE_NAMES
from final.retrieval import CANDIDATE_BUDGET, popular_candidates
from ranking import ndcg_at_k, recall_at_k

K = 20
BASELINE_PER_SOURCE = 48
BATCH_SIZE = 1024


def positive_matrix(events, users, n_items):
    rows = np.searchsorted(users, events.user.to_numpy())
    return sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, events.item.to_numpy())),
        shape=(len(users), n_items),
    )


def candidate_features(retrieval, feature_history, users, seen, day):
    ranked, fusion, related = retrieval.retrieve(users, seen, day)
    groups, positions = np.nonzero(ranked >= 0)
    items = ranked[groups, positions]
    source_scores = retrieval.score_pairs(users[groups], groups, items, fusion[groups, positions], related)
    features = feature_history.build(users[groups], items, source_scores)
    return ranked, groups, items, features


def chronological_batches(period, history, feature_history, n_items, limit=None, seed=42):
    rng = np.random.default_rng(seed)
    for day, date_events in period.groupby("day", sort=True):
        positives = date_events.loc[date_events.target.eq(1)]
        users = np.sort(positives.user.unique())
        if limit is not None and len(users) > limit:
            users = np.sort(rng.choice(users, size=limit, replace=False))
            positives = positives.loc[positives.user.isin(users)]
        truth = positive_matrix(positives, users, n_items)
        feature_history.advance(day)
        for start in range(0, len(users), BATCH_SIZE):
            part = slice(start, start + BATCH_SIZE)
            batch = users[part]
            seen = history.seen_before(batch, day)
            yield day, batch, seen, truth[part]


def collect_training(period, retrieval, history, features, per_day):
    features_parts, label_parts, group_parts = [], [], []
    offset = 0
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        _, groups, items, x = candidate_features(retrieval, features, users, seen, day)
        labels = np.asarray(truth[groups, items]).ravel()
        has_positive = np.bincount(groups, weights=labels, minlength=len(users)) > 0
        kept = has_positive[groups]
        features_parts.append(x[kept])
        label_parts.append(labels[kept])
        group_parts.append(groups[kept] + offset)
        offset += len(users)
    x, y, groups = map(np.concatenate, (features_parts, label_parts, group_parts))
    return Pool(x, y, group_id=groups, feature_names=FEATURE_NAMES), (len(y), len(np.unique(groups)), offset)


def fit_ranker(train_pool, valid_pool, threads=5):
    ranker = CatBoostRanker(loss_function="YetiRank", eval_metric=f"NDCG:top={K}",
                            iterations=140, depth=6, learning_rate=0.07, random_seed=42,
                            thread_count=threads, allow_writing_files=False, verbose=False)
    return ranker.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=20)


def ranked_by_group(groups, items, scores, n_groups, k):
    order = np.lexsort((items, -scores, groups))
    counts = np.bincount(groups, minlength=n_groups)
    starts = np.repeat(counts.cumsum() - counts, counts)
    ranks = np.arange(len(order)) - starts
    kept = ranks < k
    result = np.full((n_groups, k), -1, dtype=np.int32)
    result[groups[order[kept]], ranks[kept]] = items[order[kept]]
    return result


def estimate_overlap(models, period, history, users_limit=2000):
    day = period.day.min()
    day_users = period.loc[period.day.eq(day), "user"].unique()
    rng = np.random.default_rng(42)
    users = rng.choice(day_users, size=min(users_limit, len(day_users)), replace=False)
    source = models.recommend(users, history.seen_before(users, day), BASELINE_PER_SOURCE)
    results = []
    for left, right in [("popular", "ials"), ("popular", "neural"), ("ials", "neural")]:
        overlaps = [len(set(a).intersection(b) - {-1}) / BASELINE_PER_SOURCE
                    for a, b in zip(source[left], source[right], strict=True)]
        results.append((left, right, np.mean(overlaps)))
    return pd.DataFrame(results, columns=["Генератор 1", "Генератор 2", f"Overlap@{BASELINE_PER_SOURCE}"])


def evaluate(period, retrieval, ranker, history, feature_history, known_users, threads=5):
    ranking_rows, retrieval_rows = [], []
    for day, users, seen, truth in chronological_batches(period, history, feature_history, feature_history.n_items):
        previous = retrieval.models.recommend(users, seen, BASELINE_PER_SOURCE)
        previous_groups, previous_items = union_candidates(previous, users)
        previous_size = np.bincount(previous_groups, minlength=len(users))
        previous_union = ranked_by_group(previous_groups, previous_items, np.zeros(len(previous_items)),
                                         len(users), BASELINE_PER_SOURCE * len(previous))

        candidates, groups, items, x = candidate_features(retrieval, feature_history, users, seen, day)
        scores = ranker.predict(x, thread_count=threads)
        ranked = ranked_by_group(groups, items, scores, len(users), K)
        matched = np.where(np.arange(candidates.shape[1]) < previous_size[:, None], candidates, -1)
        fresh_popular = popular_candidates(retrieval.popular_order, seen, BASELINE_PER_SOURCE)
        candidate_lists = {
            "Три генератора по 48": previous_union,
            "Популярность, полураспад 7 дней": fresh_popular,
            "Шесть источников, тот же размер пула": matched,
            f"Шесть источников, до {CANDIDATE_BUDGET}": candidates,
        }
        final_lists = {
            "TopPopular на дату обучения": previous["popular"][:, :K],
            "TopPopular с ежедневным обновлением": fresh_popular[:, :K],
            "Объединение до CatBoost": candidates[:, :K],
            "CatBoost": ranked,
        }
        cohorts = (("Все", np.ones(len(users), dtype=bool)), ("Известные", known_users[users]),
                   ("Холодные", ~known_users[users]))
        for name, result in candidate_lists.items():
            recall = recall_at_k(truth, result)
            counts = (result >= 0).sum(axis=1)
            for cohort, mask in cohorts:
                retrieval_rows.append([name, cohort, mask.sum(), recall[mask].sum(), counts[mask].sum()])
        for name, result in final_lists.items():
            ndcg = ndcg_at_k(truth, result)
            recall = recall_at_k(truth, result)
            for cohort, mask in cohorts:
                ranking_rows.append([name, cohort, mask.sum(), ndcg[mask].sum(), recall[mask].sum()])

    def aggregate(rows, metrics):
        columns = ["Метод", "Пользователи", "n", *metrics]
        totals = pd.DataFrame(rows, columns=columns).groupby(["Метод", "Пользователи"], sort=False).sum()
        totals[metrics] = totals[metrics].div(totals.n, axis=0)
        return totals

    return (
        aggregate(retrieval_rows, ["Recall кандидатов", "Кандидатов на пользователя-день"]),
        aggregate(ranking_rows, ["NDCG@20", "Recall@20"]),
    )


def export_recommendations(retrieval, ranker, history, feature_history, user_ids, item_ids, cutoff,
                           destination, threads=5):
    feature_history.advance(cutoff)
    diversity = np.zeros(K - 1)
    recommended = np.zeros(len(item_ids), dtype=bool)
    count = 0
    temporary = destination.with_suffix(".pending")
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="", compresslevel=2) as stream:
            writer = csv.writer(stream)
            writer.writerow(["user_id", "recommendations"])
            for start in range(0, len(user_ids), BATCH_SIZE):
                users = np.arange(start, min(start + BATCH_SIZE, len(user_ids)), dtype=np.int32)
                seen = history.seen_before(users, cutoff)
                _, groups, items, x = candidate_features(retrieval, feature_history, users, seen, cutoff)
                scores = ranker.predict(x, thread_count=threads)
                ranked = ranked_by_group(groups, items, scores, len(users), K)
                assert np.all(ranked >= 0)
                assert not np.asarray(seen[np.repeat(np.arange(len(users)), K), ranked.ravel()]).any()
                recommended[ranked] = True
                external = item_ids[ranked]
                writer.writerows((user_id, " ".join(map(str, items))) for user_id, items in zip(
                    user_ids[users], external, strict=True,
                ))

                categories = feature_history.categories[ranked]
                different_pairs = np.zeros(len(users), dtype=np.int32)
                for end in range(1, K):
                    different_pairs += (categories[:, :end] != categories[:, end, None]).sum(axis=1)
                    diversity[end - 1] += (different_pairs / ((end + 1) * end / 2)).sum()
                count += len(users)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return count, recommended.sum(), pd.Series(diversity / count, index=np.arange(2, K + 1), name="Diversity")
