import numpy as np
from catboost import CatBoostRegressor

from final.features import category_codes

WINDOWS = (1, 3, 7, 14, 30, 90, 365)


def head_items(scores, eligible, k):
    items = np.flatnonzero(eligible).astype(np.int32)
    if len(items) > k:
        keys = scores[items]
        cutoff = np.partition(keys, len(items) - k)[len(items) - k]
        higher = items[keys > cutoff]
        tied = items[keys == cutoff]
        items = np.concatenate((higher, tied[:k - len(higher)]))
    return items[np.lexsort((items, -scores[items]))]


class DemandHistory:
    def __init__(self, events, catalog):
        self.days = events.day.to_numpy()
        if np.any(self.days[1:] < self.days[:-1]):
            raise ValueError("Demand history must be in chronological order.")
        self.items = events.item.to_numpy()
        self.likes = events.target.to_numpy().astype(bool)
        self.n_items = len(catalog)
        self.category = category_codes(catalog.category)[0]
        self.subcategory = category_codes(catalog.subcategory)[0]
        self.first_review = np.full(self.n_items, np.iinfo(np.int32).max, dtype=np.int32)
        self.last_review = np.full(self.n_items, -1, dtype=np.int32)
        self.last_like = np.full(self.n_items, -1, dtype=np.int32)
        self.end = 0
        self.cutoff = None

    def advance(self, cutoff):
        if self.cutoff == cutoff:
            return
        if self.cutoff is not None and cutoff < self.cutoff:
            raise ValueError("Demand snapshots must advance in chronological order.")
        end = self.days.searchsorted(cutoff)
        new_items = self.items[self.end:end]
        new_days = self.days[self.end:end]
        likes = self.likes[self.end:end]
        np.minimum.at(self.first_review, new_items, new_days)
        np.maximum.at(self.last_review, new_items, new_days)
        np.maximum.at(self.last_like, new_items[likes], new_days[likes])

        self.counts = np.empty((len(WINDOWS), self.n_items), dtype=np.float32)
        self.positive = np.empty_like(self.counts)
        for i, window in enumerate(WINDOWS):
            start = self.days.searchsorted(cutoff - window)
            ids = self.items[start:end]
            self.counts[i] = np.bincount(ids, minlength=self.n_items)
            self.positive[i] = np.bincount(ids[self.likes[start:end]], minlength=self.n_items)

        self.cutoff = cutoff
        self.end = end
        self.prior = (0.25 * self.positive[1] / 3 + 0.45 * self.positive[2] / 7
                      + 0.20 * self.positive[4] / 30 + 0.10 * self.positive[5] / 90)
        self.eligible = self.last_review >= 0

    def shortlist(self):
        return np.unique(np.concatenate([
            head_items(self.prior, self.eligible, 1400),
            head_items(self.positive[1], self.eligible, 700),
            head_items(self.positive[4], self.eligible, 700),
            head_items(self.positive[5], self.eligible, 700),
        ]))

    def features(self, items):
        counts = self.counts[:, items]
        positive = self.positive[:, items]
        age = self.cutoff - self.first_review[items]
        last_review = self.cutoff - self.last_review[items]
        last_like = np.where(self.last_like[items] >= 0, self.cutoff - self.last_like[items], 10000)
        return np.column_stack([
            np.log1p(positive.T),
            np.log1p(counts.T),
            np.log1p(age),
            np.log1p(last_review),
            np.log1p(last_like),
            (2 + positive[3]) / (3 + counts[3]),
            (4 + positive[5]) / (6 + counts[5]),
            (positive[1] + 1) / (1 + positive[4] / 10),
            (positive[2] + 1) / (1 + positive[5] * 7 / 90),
            self.category[items],
            self.subcategory[items],
            np.full(len(items), (self.cutoff + 3) % 7),
        ]).astype(np.float32, copy=False)

    def targets(self, items):
        end = self.days.searchsorted(self.cutoff + 1)
        today = self.items[self.end:end][self.likes[self.end:end]]
        return np.bincount(today, minlength=self.n_items)[items]


class DemandForecast:
    def fit(self, events, catalog, start, stop, threads=5):
        history = DemandHistory(events, catalog)
        features, labels = [], []
        for day in range(start, stop):
            history.advance(day)
            items = history.shortlist()
            features.append(history.features(items))
            labels.append(history.targets(items))
        self.model = CatBoostRegressor(
            loss_function="Poisson", iterations=160, depth=6, learning_rate=0.07,
            random_seed=42, thread_count=threads, verbose=False, allow_writing_files=False,
        )
        self.model.fit(np.concatenate(features), np.concatenate(labels))
        self.events = events
        self.catalog = catalog
        self.reset()
        return self

    def reset(self):
        self.history = DemandHistory(self.events, self.catalog)
        self.day = None

    def advance(self, day):
        if self.day == day:
            return
        if self.day is not None and day < self.day:
            self.reset()
        self.history.advance(day)
        items = self.history.shortlist()
        self.forecast = 0.02 * self.history.prior
        self.forecast[items] = self.model.predict(self.history.features(items), prediction_type="Exponent")
        self.order = head_items(self.forecast, self.history.eligible, 640)
        self.day = day
