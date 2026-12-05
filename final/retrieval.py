import numpy as np
from scipy import sparse

from final.dataset import event_matrix
from ranking import top_items

CANDIDATES_PER_SOURCE = 100
CANDIDATE_BUDGET = 240
SCORE_NAMES = ["popular_score", "ials_score", "neural_score", "recent_score",
               "medium_term_score", "related_score", "fusion_score"]


def popular_candidates(order, seen, size):
    pool_size = size + int(np.diff(seen.indptr).max(initial=0))
    pool = order[:pool_size]
    priority = -np.arange(len(pool), dtype=np.float32)
    scores = np.broadcast_to(priority, (seen.shape[0], len(pool))).copy()
    positions = top_items(scores, seen[:, pool], size)
    if positions.shape[1] < size:
        positions = np.pad(positions, ((0, 0), (0, size - positions.shape[1])), constant_values=-1)
    if not len(pool):
        return positions
    return np.where(positions >= 0, pool[positions], -1)


def fit_item_neighbors(events, shape, neighbors=80, max_history=24):
    positive = events.loc[events.target.eq(1)].groupby("user", sort=False).tail(max_history)
    users = positive.user.to_numpy()
    activity = np.bincount(users, minlength=shape[0])
    weights = (1 / np.sqrt(np.log1p(activity[users]))).astype(np.float32)
    interactions = event_matrix(positive, shape, weights)
    intersections = (interactions.T @ interactions).tocsr()
    support = np.sqrt(intersections.diagonal())
    offsets = np.zeros(shape[1] + 1, dtype=np.int32)
    indices = np.empty(min(intersections.nnz, shape[1] * neighbors), dtype=np.int32)
    values = np.empty(len(indices), dtype=np.float32)
    for item, (start, end) in enumerate(zip(intersections.indptr[:-1], intersections.indptr[1:], strict=True)):
        cols = intersections.indices[start:end]
        counts = intersections.data[start:end]
        sim = counts / (support[item] * support[cols]) * (counts / (counts + 1.5))
        sim[cols == item] = -np.inf
        shortlist = np.argsort(-sim, kind="stable")[:neighbors]
        shortlist = shortlist[np.isfinite(sim[shortlist])]
        offsets[item + 1] = offset = offsets[item] + len(shortlist)
        indices[offsets[item]:offset] = cols[shortlist]
        values[offsets[item]:offset] = sim[shortlist]
    result = sparse.csr_matrix((values[:offsets[-1]], indices[:offsets[-1]], offsets),
                               shape=(shape[1], shape[1]))
    result.sort_indices()
    return result


def sparse_top_items(scores, seen, k):
    scores = scores - scores.multiply(seen.astype(bool))
    scores.eliminate_zeros()
    rows = np.repeat(np.arange(scores.shape[0]), np.diff(scores.indptr))
    order = np.lexsort((scores.indices, -scores.data, rows))
    counts = np.diff(scores.indptr)
    ranks = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
    keep = ranks < k
    selected = np.full((scores.shape[0], k), -1, dtype=np.int32)
    selected[rows[order[keep]], ranks[keep]] = scores.indices[order[keep]]
    return selected


def merge_rankings(proposals, n_items, budget):
    n_users = proposals[0][0].shape[0]
    keys, values = [], []
    row_offsets = np.arange(n_users, dtype=np.int64)[:, None] * n_items
    for items, weight in proposals:
        valid = items >= 0
        scores = weight / (30 + np.arange(1, items.shape[1] + 1, dtype=np.float32))
        keys.append((row_offsets + items)[valid])
        values.append(np.broadcast_to(scores, items.shape)[valid])
    keys = np.concatenate(keys)
    values = np.concatenate(values)
    if not len(keys):
        return (np.full((n_users, budget), -1, dtype=np.int32),
                np.zeros((n_users, budget), dtype=np.float32))

    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    distinct = sorted_keys[starts]
    scores = np.add.reduceat(values[order], starts)
    groups, items = np.divmod(distinct, n_items)
    order = np.lexsort((items, -scores, groups))
    sizes = np.bincount(groups, minlength=n_users)
    ranks = np.arange(len(order)) - np.repeat(sizes.cumsum() - sizes, sizes)
    selected = order[ranks < budget]
    relative_rank = ranks[ranks < budget]
    ranked = np.full((n_users, budget), -1, dtype=np.int32)
    fusion = np.zeros((n_users, budget), dtype=np.float32)
    ranked[groups[selected], relative_rank] = items[selected]
    fusion[groups[selected], relative_rank] = scores[selected]
    return ranked, fusion


class DailyCandidates:
    def __init__(self, models, events, positive_dates, graph):
        self.models = models
        self.days = events.day.to_numpy()
        self.items = events.item.to_numpy()
        self.weights = 0.25 + 0.75 * events.target.to_numpy(dtype=np.float32)
        self.positive_dates = positive_dates
        self.graph = graph
        self.n_items = graph.shape[0]
        self.cutoff = None

    def advance(self, cutoff):
        if cutoff == self.cutoff:
            return
        end = self.days.searchsorted(cutoff)
        self.recent = self._decayed_counts(cutoff, end, 7)
        self.medium = self._decayed_counts(cutoff, end, 60)
        self.popular_order = self._observed_order(self.recent)
        self.trend_order = self._observed_order(self._decayed_counts(cutoff, end, 14))
        self.medium_order = self._observed_order(self.medium)
        self.cutoff = cutoff

    def _decayed_counts(self, cutoff, end, half_life):
        start = self.days.searchsorted(cutoff - 8 * half_life)
        weight = np.exp2(-(cutoff - 1 - self.days[start:end]) / half_life)
        count = np.bincount(self.items[start:end], weights=weight * self.weights[start:end],
                            minlength=self.n_items)
        return count.astype(np.float32)

    def _observed_order(self, scores):
        current = np.flatnonzero(scores > 0).astype(np.int32)
        return current[np.argsort(-scores[current], kind="stable")]

    def _related(self, users, cutoff):
        history = self.positive_dates[users]
        rows = np.repeat(np.arange(len(users)), np.diff(history.indptr))
        prior = history.data < cutoff
        rows, dates, items = rows[prior], history.data[prior], history.indices[prior]
        order = np.lexsort((items, -dates, rows))
        counts = np.bincount(rows, minlength=len(users))
        ranks = np.arange(len(rows)) - np.repeat(counts.cumsum() - counts, counts)
        seeds = order[ranks < 5]
        weights = np.exp2(-(cutoff - 1 - dates[seeds]) / 365).astype(np.float32)
        positive = sparse.csr_matrix((weights, (rows[seeds], items[seeds])),
                                     shape=(len(users), self.n_items))
        return positive @ self.graph

    def retrieve(self, users, seen, cutoff, budget=CANDIDATE_BUDGET):
        self.advance(cutoff)
        size = CANDIDATES_PER_SOURCE
        related = self._related(users, cutoff)
        personalized = self.models.personalized(users, seen, size)
        proposals = [
            (popular_candidates(self.popular_order, seen, size), 1.00),
            (popular_candidates(self.trend_order, seen, size), 0.90),
            (popular_candidates(self.medium_order, seen, size), 0.80),
            (sparse_top_items(related, seen, size), 0.85),
            (personalized["ials"], 0.75),
            (personalized["neural"], 0.75),
        ]
        ranked, fusion = merge_rankings(proposals, self.n_items, budget)
        return ranked, fusion, related

    def score_pairs(self, users, groups, items, fusion, related):
        preference = np.asarray(related[groups, items]).ravel()
        return np.column_stack([
            self.models.score_pairs(users, items),
            np.log1p(self.recent[items]),
            np.log1p(self.medium[items]),
            preference,
            fusion,
        ]).astype(np.float32, copy=False)


def positive_history(events, shape):
    positives = events.loc[events.target.eq(1)]
    return event_matrix(positives, shape, positives.day.to_numpy())
