import numpy as np
from implicit.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from usearch.index import Index

from final.dataset import event_matrix
from ranking import top_items

GENERATORS = ("popular", "ials", "neural")


class NeuralRetrieval(nn.Module):
    def __init__(self, shape, factors=16):
        super().__init__()
        self.users = nn.Embedding(shape[0], factors, sparse=True)
        self.items = nn.Embedding(shape[1], factors, sparse=True)
        self.bias = nn.Embedding(shape[1], 1, sparse=True)
        self.user_layer = nn.Linear(factors, factors)
        self.item_layer = nn.Linear(factors, factors)
        nn.init.normal_(self.users.weight, std=0.15)
        nn.init.normal_(self.items.weight, std=0.15)
        nn.init.zeros_(self.bias.weight)

    def user_vectors(self, embedding):
        return embedding + self.user_layer(embedding).tanh()

    def item_vectors(self, embedding):
        return embedding + self.item_layer(embedding).tanh()

    def forward(self, users, items):
        user = self.user_vectors(self.users(users))
        item = self.item_vectors(self.items(items))
        return 2 * (user * item).sum(dim=1) + self.bias(items).squeeze(1)


def sample_unseen(users, observed, catalog, rng):
    items = rng.choice(catalog, size=len(users))
    invalid = np.asarray(observed[users, items]).ravel() > 0
    while invalid.any():
        items[invalid] = rng.choice(catalog, size=invalid.sum())
        invalid[invalid] = np.asarray(observed[users[invalid], items[invalid]]).ravel() > 0
    return items


def train_neural(events, shape, observed, catalog, seed, threads, epochs=2):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    positives = events.loc[events.target.eq(1)]
    users = positives.user.to_numpy()
    items = positives.item.to_numpy()
    model = NeuralRetrieval(shape)
    sparse_optimizer = torch.optim.SparseAdam(
        [model.users.weight, model.items.weight, model.bias.weight], lr=0.025,
    )
    dense_optimizer = torch.optim.AdamW(
        [*model.user_layer.parameters(), *model.item_layer.parameters()], lr=0.004,
    )
    assert np.diff(observed.indptr).max() < len(catalog)

    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(users))
        for start in range(0, len(order), 4096):
            batch = order[start:start + 4096]
            batch_users, batch_items = users[batch], items[batch]
            negatives = sample_unseen(batch_users, observed, catalog, rng)
            all_users = torch.from_numpy(np.tile(batch_users, 2))
            all_items = torch.from_numpy(np.concatenate([batch_items, negatives]))
            labels = torch.zeros(len(all_users))
            labels[:len(batch)] = 1

            sparse_optimizer.zero_grad(set_to_none=True)
            dense_optimizer.zero_grad(set_to_none=True)
            logits = model(all_users, all_items)
            F.binary_cross_entropy_with_logits(logits, labels).backward()
            sparse_optimizer.step()
            dense_optimizer.step()

    model.eval()
    with torch.inference_mode():
        user_vectors = model.user_vectors(model.users.weight).numpy()
        item_vectors = 2 * model.item_vectors(model.items.weight).numpy()
        bias = model.bias.weight.squeeze(1).numpy().copy()
    return user_vectors, item_vectors, bias


class CandidateModels:
    def fit(self, events, shape, cutoff, threads=5, seed=42, neural_epochs=2):
        assert len(events) and events.day.max() < cutoff
        rows = events.user.to_numpy()
        columns = events.item.to_numpy()
        positive = events.target.to_numpy() > 0
        self.available = np.bincount(columns, minlength=shape[1]) > 0
        self.warm = np.bincount(rows[positive], minlength=shape[0]) >= 2
        catalog = np.flatnonzero(self.available).astype(np.int32)
        recency = 0.05 + np.exp2(-(cutoff - 1 - events.day.to_numpy()) / 120)
        popularity = np.bincount(columns, weights=recency * (0.25 + 0.75 * positive), minlength=shape[1])
        self.popular = np.log1p(popularity).astype(np.float32)
        observed = event_matrix(events, shape, np.ones(len(events), dtype=np.int8))

        confidence = event_matrix(events, shape, np.where(positive, 5.0, -2.0).astype(np.float32))
        with threadpool_limits(limits=1, user_api="blas"):
            als = AlternatingLeastSquares(factors=24, iterations=10, regularization=0.08,
                                          use_gpu=False, random_state=seed, num_threads=threads)
            als.fit(confidence, show_progress=False)
        self.als_users, self.als_items = als.user_factors, als.item_factors
        self.ncf_users, self.ncf_items, self.ncf_bias = train_neural(
            events, shape, observed, catalog, seed, threads, neural_epochs,
        )
        self.threads = threads
        self.cuda_items = None
        self.popular_order = catalog[np.lexsort((catalog, -self.popular[catalog]))]
        self.indices = {
            "ials": self._make_index(catalog, self.als_items[catalog]),
            "neural": self._make_index(catalog, np.column_stack([self.ncf_items[catalog], self.ncf_bias[catalog]])),
        }
        return self

    def _make_index(self, keys, vectors):
        index = Index(ndim=vectors.shape[1], metric="ip", dtype="f32",
                      connectivity=20, expansion_add=96, expansion_search=96, enable_key_lookups=False)
        index.add(keys.astype(np.uint64), vectors, threads=self.threads)
        return index

    def _exact(self, name, users, seen, k):
        if name == "ials":
            values = self.als_users[users] @ self.als_items.T
        else:
            values = self.ncf_users[users] @ self.ncf_items.T
            values += self.ncf_bias
        values[:, ~self.available] = -np.inf
        return top_items(values, seen, k)

    def _from_index(self, name, users, seen, k):
        if name == "ials":
            vectors = self.als_users[users]
        else:
            vectors = np.column_stack([self.ncf_users[users], np.ones(len(users), dtype=np.float32)])
        matches = self.indices[name].search(vectors, count=k + 24, threads=self.threads)
        keys = matches.keys.astype(np.int32).reshape(len(users), -1)
        counts = np.array([len(matches)]) if len(users) == 1 else matches.counts
        valid = np.arange(keys.shape[1]) < counts[:, None]
        seen_pairs = np.asarray(seen[np.repeat(np.arange(len(users)), keys.shape[1]),
                                     np.where(valid, keys, 0).ravel()]).reshape(keys.shape) > 0
        order = np.argsort(~valid | seen_pairs, axis=1, kind="stable")[:, :k]
        top = np.take_along_axis(keys, order, axis=1)
        needs_exact = (valid & ~seen_pairs).sum(axis=1) < k
        if needs_exact.any():
            top[needs_exact] = self._exact(name, users[needs_exact], seen[needs_exact], k)
        return top

    def enable_cuda(self):
        if not torch.cuda.is_available():
            return False
        self.cuda_items = {
            "ials": torch.as_tensor(self.als_items.T.copy(), device="cuda"),
            "neural": torch.as_tensor(
                np.column_stack([self.ncf_items, self.ncf_bias]).T.copy(), device="cuda",
            ),
        }
        self.cuda_unavailable = torch.as_tensor(~self.available, device="cuda")
        return True

    @torch.inference_mode()
    def cuda_top_items(self, name, users, seen, k):
        factors = self.als_users[users] if name == "ials" else np.column_stack(
            [self.ncf_users[users], np.ones(len(users), dtype=np.float32)],
        )
        result = np.empty((len(users), k), dtype=np.int32)
        for start in range(0, len(users), 128):
            batch = slice(start, start + 128)
            queries = torch.as_tensor(factors[batch], device="cuda")
            scores = queries @ self.cuda_items[name]
            scores[:, self.cuda_unavailable] = -torch.inf
            row, col = seen[batch].nonzero()
            scores[torch.as_tensor(row, device="cuda"), torch.as_tensor(col, device="cuda")] = -torch.inf
            values, items = torch.topk(scores, k, dim=1)
            items = items.masked_fill(torch.isneginf(values), -1)
            result[batch] = items.cpu().numpy()
        return result

    def personalized(self, users, seen, k):
        hot = np.flatnonzero(self.warm[users])
        result = {name: np.full((len(users), k), -1, dtype=np.int32) for name in ("ials", "neural")}
        if hot.size:
            relevant_users, relevant_seen = users[hot], seen[hot]
            search = self.cuda_top_items if self.cuda_items is not None else self._from_index
            for name in result:
                result[name][hot] = search(name, relevant_users, relevant_seen, k)
        return result

    def recommend(self, users, seen, k):
        pool_size = k + int(np.diff(seen.indptr).max(initial=0))
        indices = self.popular_order[:pool_size]
        scores = np.broadcast_to(self.popular[indices], (len(users), len(indices))).copy()
        top_popular = top_items(scores, seen[:, indices], k)
        top_popular = np.where(top_popular >= 0, indices[top_popular], -1)
        result = {"popular": top_popular}
        hot = np.flatnonzero(self.warm[users])
        if hot.size:
            relevant_users = users[hot]
            for name in ("ials", "neural"):
                top = top_popular.copy()
                top[hot] = self._from_index(name, relevant_users, seen[hot], k)
                result[name] = top
        else:
            result.update(ials=top_popular.copy(), neural=top_popular.copy())
        return result

    def score_pairs(self, users, items):
        result = np.zeros((len(items), len(GENERATORS)), dtype=np.float32)
        known_item = (items >= 0) & (items < len(self.available))
        known_item[known_item] &= self.available[items[known_item]]
        result[known_item, 0] = self.popular[items[known_item]]
        warm = known_item & (users >= 0) & (users < len(self.warm))
        warm[warm] &= self.warm[users[warm]]
        u, i = users[warm], items[warm]
        result[warm, 1] = np.einsum("ij,ij->i", self.als_users[u], self.als_items[i])
        result[warm, 2] = (np.einsum("ij,ij->i", self.ncf_users[u], self.ncf_items[i])
                           + self.ncf_bias[i])
        return result


def union_candidates(source, users):
    items = np.sort(np.column_stack([source[name] for name in GENERATORS]), axis=1)
    groups = np.broadcast_to(np.arange(len(users))[:, None], items.shape)
    unique = (items >= 0) & np.column_stack(
        [np.ones(len(items), dtype=bool), items[:, 1:] != items[:, :-1]],
    )
    return groups[unique], items[unique]
