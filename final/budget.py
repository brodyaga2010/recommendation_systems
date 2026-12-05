import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from final.features import FEATURE_NAMES
from final.pipeline import K, chronological_batches, ranked_by_group
from final.retrieval import merge_rankings, popular_candidates
from ranking import ndcg_at_k, recall_at_k

BUDGET = 160
WIDE_BUDGET = 560
WIDE_FEATURES = FEATURE_NAMES + ["forecast_score", "forecast_rank", "favorite_category"]
BUDGET_FEATURES = WIDE_FEATURES + ["selector_score"]


def take_positions(groups, items, scores, n_groups, k):
    order = np.lexsort((items, -scores, groups))
    sizes = np.bincount(groups, minlength=n_groups)
    offsets = np.repeat(sizes.cumsum() - sizes, sizes)
    return order[np.arange(len(order)) - offsets < k]


class FixedBudgetCandidates:
    def __init__(self, daily, demand):
        self.daily = daily
        self.demand = demand
        self.cutoff = None
        self.screener = None
        self.selector = "Обученный отбор"

    def advance(self, day, category):
        if self.cutoff == day:
            return

        self.demand.advance(day)
        self.forecast_rank = np.full(len(category), len(self.demand.order) + 1, dtype=np.int32)
        self.forecast_rank[self.demand.order] = np.arange(1, len(self.demand.order) + 1)

        available = np.flatnonzero(self.demand.history.eligible)
        order = available[np.lexsort((available, -self.demand.forecast[available], category[available]))]
        categories, starts = np.unique(category[order], return_index=True)
        self.category_orders = {
            int(group): order[first:last]
            for group, first, last in zip(categories, starts, np.r_[starts[1:], len(order)], strict=True)
        }
        self.cutoff = day

    def wide_candidates(self, feature_history, users, seen, day):
        category = feature_history.categories
        self.advance(day, category)
        previous, _, related = self.daily.retrieve(users, seen, day)

        interests = feature_history.category_positive[users]
        favorites = np.asarray(interests.argmax(axis=1)).ravel()
        forecast = popular_candidates(self.demand.order, seen, 360)
        by_category = np.full((len(users), 64), -1, dtype=np.int32)
        for group in np.unique(favorites[favorites > 0]):
            rows = np.flatnonzero(favorites == group)
            order = self.category_orders.get(group)
            if order is not None:
                by_category[rows] = popular_candidates(order, seen[rows], by_category.shape[1])

        ranked, fusion = merge_rankings(
            [(forecast, 1.15), (previous, 0.85), (by_category, 0.35)],
            len(category), WIDE_BUDGET,
        )
        groups, positions = np.nonzero(ranked >= 0)
        items = ranked[groups, positions]
        fusion = fusion[groups, positions]
        source_scores = self.daily.score_pairs(users[groups], groups, items, fusion, related)
        x = np.column_stack([
            feature_history.build(users[groups], items, source_scores),
            np.log1p(self.demand.forecast[items]),
            1.0 / self.forecast_rank[items],
            (category[items] != 0) & (category[items] == favorites[groups]),
        ]).astype(np.float32, copy=False)
        return groups, items, x, fusion, forecast[:, :BUDGET]

    def screening_scores(self, x, threads=5):
        return self.screener.predict(x, prediction_type="RawFormulaVal", thread_count=threads)

    def choose(self, feature_history, users, seen, day, threads=5):
        groups, items, x, fusion, _ = self.wide_candidates(feature_history, users, seen, day)
        logits = self.screening_scores(x, threads)
        scores = {
            "Обученный отбор": logits,
            "Объединение": fusion,
            "Прогноз спроса": self.demand.forecast[items],
        }[self.selector]
        keep = take_positions(groups, items, scores, len(users), BUDGET)
        return groups[keep], items[keep], np.column_stack((x[keep], logits[keep])).astype(np.float32)


def fit_screener(retrieval, period, history, features, per_day=125, threads=5):
    x_parts, y_parts, weights = [], [], []
    rng = np.random.default_rng(42)
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        groups, items, x, _, _ = retrieval.wide_candidates(features, users, seen, day)
        y = np.asarray(truth[groups, items]).ravel()
        counts = np.bincount(groups, minlength=len(users))
        keep_probability = np.minimum(1, 40 / counts[groups])
        keep = (y > 0) | (rng.random(len(y)) < keep_probability)
        per_group = np.maximum(1, np.diff(truth.indptr))
        weight = np.where(y > 0, 1.0, 1.0 / keep_probability) / per_group[groups]
        x_parts.append(x[keep])
        y_parts.append(y[keep])
        weights.append(weight[keep])

    pool = Pool(np.concatenate(x_parts), np.concatenate(y_parts), weight=np.concatenate(weights),
                feature_names=WIDE_FEATURES)
    retrieval.screener = CatBoostClassifier(
        loss_function="Logloss", iterations=160, depth=6, learning_rate=0.07,
        random_seed=42, thread_count=threads, verbose=False, allow_writing_files=False,
    )
    retrieval.screener.fit(pool)
    return pool.num_row()


def validate_selectors(retrieval, period, history, features, per_day=180):
    methods = ["Прогноз спроса", "Объединение", "Обученный отбор"]
    totals = np.zeros(len(methods))
    total_coverage = 0.0
    count = 0
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        groups, items, x, fusion, forecast = retrieval.wide_candidates(features, users, seen, day)
        logits = retrieval.screening_scores(x)
        rule = ranked_by_group(groups, items, fusion, len(users), BUDGET)
        learned = ranked_by_group(groups, items, logits, len(users), BUDGET)
        for i, ranked in enumerate((forecast, rule, learned)):
            totals[i] += recall_at_k(truth, ranked).sum()
        oracle = ranked_by_group(groups, items, fusion, len(users), WIDE_BUDGET)
        total_coverage += recall_at_k(truth, oracle).sum()
        count += len(users)
    recall = pd.Series(totals / count, index=methods, name=f"Recall кандидатов при {BUDGET}")
    return recall, total_coverage / count, count


def collect_ranker_pool(retrieval, period, history, features, per_day):
    x_parts, y_parts, g_parts = [], [], []
    offset = 0
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        groups, items, x = retrieval.choose(features, users, seen, day)
        y = np.asarray(truth[groups, items]).ravel()
        hit = np.bincount(groups, weights=y, minlength=len(users)) > 0
        keep = hit[groups]
        x_parts.append(x[keep])
        y_parts.append(y[keep])
        g_parts.append(groups[keep] + offset)
        offset += len(users)
    x, y, groups = map(np.concatenate, (x_parts, y_parts, g_parts))
    return Pool(x, y, group_id=groups, feature_names=BUDGET_FEATURES), len(np.unique(groups))


def fit_budget_ranker(train, validation, threads=5):
    ranker = CatBoostRanker(loss_function="YetiRank", eval_metric=f"NDCG:top={K}",
                            iterations=140, depth=6, learning_rate=0.07, random_seed=42,
                            thread_count=threads, allow_writing_files=False, verbose=False)
    return ranker.fit(train, eval_set=validation, early_stopping_rounds=20)


def evaluate_budget(retrieval, ranker, period, history, features, known_users, per_day=None, threads=5):
    totals = []
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        groups, items, x = retrieval.choose(features, users, seen, day, threads)
        candidates = ranked_by_group(groups, items, np.zeros(len(items)), len(users), BUDGET)
        coverage = recall_at_k(truth, candidates)
        num = (candidates >= 0).sum(axis=1)
        round_one = ranked_by_group(groups, items, x[:, -1], len(users), K)
        final = ranked_by_group(groups, items, ranker.predict(x, thread_count=threads), len(users), K)
        cohorts = (("Все", np.ones(len(users), dtype=bool)), ("Известные", known_users[users]),
                   ("Холодные", ~known_users[users]))
        for name, result in (("Отбор", round_one), ("Ранкер", final)):
            ndcg, recall = ndcg_at_k(truth, result), recall_at_k(truth, result)
            for cohort, mask in cohorts:
                totals.append((name, cohort, mask.sum(), num[mask].sum(), coverage[mask].sum(),
                               ndcg[mask].sum(), recall[mask].sum()))
    fields = ["Средний пул", "Recall кандидатов", "NDCG@20", "Recall@20"]
    summary = pd.DataFrame(totals, columns=["Метод", "Пользователи", "n", *fields])
    summary = summary.groupby(["Метод", "Пользователи"], sort=False).sum()
    summary[fields] = summary[fields].div(summary.n, axis=0)
    return summary
