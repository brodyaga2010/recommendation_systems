import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from final.budget import BUDGET, WIDE_BUDGET, WIDE_FEATURES, FixedBudgetCandidates, take_positions
from final.pipeline import K, chronological_batches, ranked_by_group
from ranking import ndcg_at_k, recall_at_k

EXTRA = ["cold_recent", "cold_medium", "returning_recent", "returning_medium",
         "cohort_popularity", "title_similarity", "no_history"]
SCREEN_FEATURES = WIDE_FEATURES + EXTRA
COHORT_SCORE_INDEX = SCREEN_FEATURES.index("cohort_popularity")
RANK_FEATURES = SCREEN_FEATURES + ["pointwise_score", "pairwise_score"]
SELECTORS = ("Классификатор", "Попарный отбор", "Средний ранг", "Популярность группы")


class CohortPopularity:
    def __init__(self, events, shape):
        self.days = events.day.to_numpy()
        self.items = events.item.to_numpy()
        self.weight = 0.25 + 0.75 * events.target.to_numpy(dtype=np.float32)
        user = events.user.to_numpy()
        first = np.full(shape[0], np.iinfo(np.int32).max, dtype=np.int32)
        np.minimum.at(first, user, self.days)
        self.cold_event = self.days == first[user]
        self.n_items = shape[1]
        self.cutoff = None

    def advance(self, day):
        if self.cutoff == day:
            return
        end = self.days.searchsorted(day)
        counts = []
        for half_life in (7, 14):
            start = self.days.searchsorted(day - 8 * half_life)
            weight = np.exp2(-(day - 1 - self.days[start:end]) / half_life) * self.weight[start:end]
            items, cold = self.items[start:end], self.cold_event[start:end]
            counts.append(np.stack([
                np.bincount(items[cold], weights=weight[cold], minlength=self.n_items),
                np.bincount(items[~cold], weights=weight[~cold], minlength=self.n_items),
            ]).astype(np.float32))
        self.recent, self.medium = counts
        self.cutoff = day

    def score(self, items, cold):
        group = (~cold).astype(np.int32)
        return 0.70 * self.medium[group, items] + 0.30 * self.medium[:, items].sum(axis=0)


class TitleHistory:
    def __init__(self, catalog, trained_items, positive_dates):
        vectorizer = HashingVectorizer(
            n_features=2 ** 16, ngram_range=(1, 2), stop_words="english",
            alternate_sign=False, binary=True, dtype=np.float32,
        )
        tokens = vectorizer.transform(catalog.title.fillna("").to_list())
        svd = TruncatedSVD(n_components=40, n_iter=4, random_state=42).fit(tokens[trained_items])
        self.item_vectors = normalize(svd.transform(tokens), copy=False)
        self.dates = positive_dates

    def affinity(self, users, cutoff, groups, items):
        history = self.dates[users]
        rows = np.repeat(np.arange(len(users)), np.diff(history.indptr))
        prior = history.data < cutoff
        rows, days, rated = rows[prior], history.data[prior], history.indices[prior]
        order = np.lexsort((rated, -days, rows))
        counts = np.bincount(rows, minlength=len(users))
        ranks = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
        seeds = order[ranks < 5]
        weights = np.exp2(-(cutoff - 1 - days[seeds]) / 365).astype(np.float32)
        matrix = sparse.csr_matrix((weights, (rows[seeds], rated[seeds])),
                                  shape=(len(users), self.item_vectors.shape[0]))
        profiles = normalize(matrix @ self.item_vectors, copy=False)
        values = np.zeros(len(items), dtype=np.float32)
        hot = counts[groups] > 0
        values[hot] = np.einsum("ij,ij->i", profiles[groups[hot]], self.item_vectors[items[hot]])
        return values


def rank_percentile(groups, items, scores, n_groups):
    order = np.lexsort((items, -scores, groups))
    sizes = np.bincount(groups, minlength=n_groups)
    offsets = np.repeat(sizes.cumsum() - sizes, sizes)
    quality = np.empty(len(order), dtype=np.float32)
    quality[order] = 1 - (np.arange(len(order)) - offsets) / sizes[groups[order]]
    return quality


class CohortSelector(FixedBudgetCandidates):
    def __init__(self, daily, demand, popularity, titles):
        super().__init__(daily, demand)
        self.popularity = popularity
        self.titles = titles
        self.choices = ("Классификатор", "Классификатор")

    def wide_candidates(self, feature_history, users, seen, day):
        groups, items, x, fusion, forecast = super().wide_candidates(feature_history, users, seen, day)
        self.popularity.advance(day)
        cold = np.diff(seen.indptr) == 0
        score = self.popularity.score(items, cold[groups])
        title_affinity = self.titles.affinity(users, day, groups, items)
        x = np.column_stack([
            x,
            np.log1p(self.popularity.recent[:, items].T),
            np.log1p(self.popularity.medium[:, items].T),
            np.log1p(score),
            title_affinity,
            cold[groups],
        ]).astype(np.float32, copy=False)
        return groups, items, x, fusion, forecast

    def score_methods(self, groups, items, x, n_users, threads=5):
        pointwise = self.screener.predict(x, prediction_type="RawFormulaVal", thread_count=threads)
        pairwise = self.pairwise.predict(x, thread_count=threads)
        blend = 0.65 * rank_percentile(groups, items, pointwise, n_users) + 0.35 * rank_percentile(
            groups, items, pairwise, n_users,
        )
        return dict(zip(SELECTORS, (pointwise, pairwise, blend, x[:, COHORT_SCORE_INDEX]), strict=True))

    def choose(self, features, users, seen, day, threads=5):
        groups, items, x, _, _ = self.wide_candidates(features, users, seen, day)
        methods = self.score_methods(groups, items, x, len(users), threads)
        cold = np.diff(seen.indptr) == 0
        scores = np.where(cold[groups], methods[self.choices[0]], methods[self.choices[1]])
        keep = take_positions(groups, items, scores, len(users), BUDGET)
        selected = np.column_stack([
            x[keep], methods["Классификатор"][keep], methods["Попарный отбор"][keep],
        ]).astype(np.float32, copy=False)
        return groups[keep], items[keep], selected, groups, items


def fit_selectors(retrieval, period, history, features, per_day=300, threads=5, gpu=False):
    x_parts, y_parts, g_parts, weights = [], [], [], []
    offset = 0
    rng = np.random.default_rng(42)
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        groups, items, x, fusion, _ = retrieval.wide_candidates(features, users, seen, day)
        y = np.asarray(truth[groups, items]).ravel()
        hard = np.zeros(len(items), dtype=bool)
        hard[take_positions(groups, items, fusion, len(users), 28)] = True
        hard[take_positions(groups, items, x[:, COHORT_SCORE_INDEX], len(users), 24)] = True
        counts = np.bincount(groups[~hard], minlength=len(users))
        keep_probability = np.minimum(1, 32 / np.maximum(counts[groups], 1))
        keep = (y > 0) | hard | (rng.random(len(y)) < keep_probability)
        per_group = np.maximum(1, np.diff(truth.indptr))
        weight = np.where((y > 0) | hard, 1, 1 / keep_probability) / per_group[groups]
        x_parts.append(x[keep])
        y_parts.append(y[keep])
        g_parts.append(groups[keep] + offset)
        weights.append(weight[keep])
        offset += len(users)
    x, y, groups, weights = map(np.concatenate, (x_parts, y_parts, g_parts, weights))

    settings = dict(iterations=150, depth=6, learning_rate=0.07, random_seed=42,
                    thread_count=threads, verbose=False, allow_writing_files=False)
    if gpu:
        settings.update(task_type="GPU", devices="0", gpu_ram_part=0.35)
    retrieval.screener = CatBoostClassifier(loss_function="Logloss", **settings)
    retrieval.screener.fit(Pool(x, y, weight=weights, feature_names=SCREEN_FEATURES))

    positive_groups = np.bincount(groups, weights=y, minlength=offset) > 0
    keep = positive_groups[groups]
    retrieval.pairwise = CatBoostRanker(loss_function="PairLogit", **settings)
    retrieval.pairwise.fit(Pool(x[keep], y[keep], group_id=groups[keep], feature_names=SCREEN_FEATURES))
    return len(y), int(keep.sum())


def choose_selection(retrieval, period, history, features, per_day=180):
    hits = np.zeros((len(SELECTORS), 2))
    wide_hits = np.zeros(2)
    counts = np.zeros(2, dtype=int)
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        groups, items, x, fusion, _ = retrieval.wide_candidates(features, users, seen, day)
        methods = retrieval.score_methods(groups, items, x, len(users))
        cold = np.diff(seen.indptr) == 0
        cohorts = (cold, ~cold)
        broad = ranked_by_group(groups, items, fusion, len(users), WIDE_BUDGET)
        wide_recall = recall_at_k(truth, broad)
        for column, mask in enumerate(cohorts):
            counts[column] += mask.sum()
            wide_hits[column] += wide_recall[mask].sum()
        for row, name in enumerate(SELECTORS):
            ranked = ranked_by_group(groups, items, methods[name], len(users), BUDGET)
            recalls = recall_at_k(truth, ranked)
            for column, mask in enumerate(cohorts):
                hits[row, column] += recalls[mask].sum()
    summary = pd.DataFrame(hits / counts, index=SELECTORS, columns=["Без истории", "С историей"])
    summary["Все"] = hits.sum(axis=1) / counts.sum()
    retrieval.choices = tuple(summary.iloc[:, :2].idxmax())
    return summary, wide_hits / counts, counts


def fit_final_ranker(retrieval, train, validation, history, features, threads=5, gpu=False):
    def assemble(period, per_day):
        x_parts, y_parts, g_parts = [], [], []
        offset = 0
        for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
            groups, items, x, _, _ = retrieval.choose(features, users, seen, day)
            y = np.asarray(truth[groups, items]).ravel()
            hit = np.bincount(groups, weights=y, minlength=len(users)) > 0
            keep = hit[groups]
            x_parts.append(x[keep])
            y_parts.append(y[keep])
            g_parts.append(groups[keep] + offset)
            offset += len(users)
        x, y, groups = map(np.concatenate, (x_parts, y_parts, g_parts))
        return Pool(x, y, group_id=groups, feature_names=RANK_FEATURES)

    train_pool = assemble(train, 400)
    valid_pool = assemble(validation, 250)
    settings = dict(loss_function="YetiRank", eval_metric=f"NDCG:top={K}",
                    iterations=145, depth=6, learning_rate=0.07, random_seed=42,
                    thread_count=threads, allow_writing_files=False, verbose=False)
    if gpu:
        settings.update(task_type="GPU", devices="0", gpu_ram_part=0.35)
    return CatBoostRanker(**settings).fit(train_pool, eval_set=valid_pool, early_stopping_rounds=20)


def measure_retrieval(retrieval, ranker, period, history, features, decision=None, per_day=None):
    rows = []
    for day, users, seen, truth in chronological_batches(period, history, features, features.n_items, per_day):
        groups, items, x, wide_groups, wide_items = retrieval.choose(features, users, seen, day)
        cold = np.diff(seen.indptr) == 0
        masks = (("Все", np.ones(len(users), dtype=bool)), ("Без истории", cold), ("С историей", ~cold))
        candidates = ranked_by_group(groups, items, np.zeros(len(items)), len(users), BUDGET)
        coverage = recall_at_k(truth, candidates)
        wide_relevance = np.asarray(truth[wide_groups, wide_items]).ravel()
        wide_hits = np.bincount(wide_groups, weights=wide_relevance, minlength=len(users))
        wide_coverage = wide_hits / np.diff(truth.indptr)
        budget = (candidates >= 0).sum(axis=1)
        pointwise = x[:, -2]
        pairwise = x[:, -1]
        final = ranker.predict(x, thread_count=5)
        mix = 0.60 * rank_percentile(groups, items, final, len(users)) + 0.40 * rank_percentile(
            groups, items, pointwise, len(users),
        )
        variants = {"Классификатор": pointwise, "Попарный": pairwise, "CatBoost": final, "Смесь": mix}
        if decision is not None:
            variants = {"Выбранный порядок": np.where(cold[groups], variants[decision[0]], variants[decision[1]])}
        for name, scores in variants.items():
            ranked = ranked_by_group(groups, items, scores, len(users), K)
            ndcg, recall = ndcg_at_k(truth, ranked), recall_at_k(truth, ranked)
            for cohort, mask in masks:
                rows.append([name, cohort, mask.sum(), budget[mask].sum(), wide_coverage[mask].sum(),
                             coverage[mask].sum(), ndcg[mask].sum(), recall[mask].sum()])

    metrics = ["Средний пул", "Recall широкого пула", "Recall кандидатов", "NDCG@20", "Recall@20"]
    summary = pd.DataFrame(rows, columns=["Метод", "Когорта", "n", *metrics])
    summary = summary.groupby(["Метод", "Когорта"], sort=False).sum()
    summary[metrics] = summary[metrics].div(summary.n, axis=0)
    return summary
