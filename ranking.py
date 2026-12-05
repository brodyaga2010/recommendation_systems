import numpy as np


def top_items(scores, seen, k):
    batch_rows, seen_items = seen.nonzero()
    scores[batch_rows, seen_items] = -np.inf
    k = min(k, scores.shape[1])
    if not k:
        return np.empty((len(scores), 0), dtype=np.int32)

    selected = np.argpartition(scores, -k, axis=1)[:, -k:]
    selected_scores = np.take_along_axis(scores, selected, axis=1)
    order = np.lexsort((selected, -selected_scores), axis=1)
    selected = np.take_along_axis(selected, order, axis=1)
    selected[np.isneginf(np.take_along_axis(selected_scores, order, axis=1))] = -1
    return selected.astype(np.int32)


def recommend_factors(user_factors, item_factors, seen, k, batch_size=512):
    batches = []
    for start in range(0, seen.shape[0], batch_size):
        users = slice(start, start + batch_size)
        scores = user_factors[users] @ item_factors.T
        batches.append(top_items(scores, seen[users], k))
    return np.concatenate(batches)


def ranked_values(relevance, items):
    row_ids = np.repeat(np.arange(len(items)), items.shape[1])
    values = np.asarray(relevance[row_ids, np.maximum(items, 0).ravel()]).reshape(items.shape)
    return np.where(items >= 0, values, 0)


def ndcg_at_k(relevance, items):
    if not items.shape[1]:
        return np.zeros(len(items))
    discounts = 1 / np.log2(np.arange(2, items.shape[1] + 2))
    dcg = (ranked_values(relevance, items) * discounts).sum(axis=1)
    ideal = np.fromiter(
        (np.sort(relevance.data[start:end])[-items.shape[1]:][::-1] @
         discounts[:min(end - start, items.shape[1])]
         for start, end in zip(relevance.indptr[:-1], relevance.indptr[1:])),
        dtype=float, count=relevance.shape[0],
    )
    return np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)


def recall_at_k(relevance, items):
    hits = np.count_nonzero(ranked_values(relevance, items), axis=1)
    relevant_counts = np.diff(relevance.indptr)
    return np.divide(hits, relevant_counts, out=np.zeros(len(hits)), where=relevant_counts > 0)
