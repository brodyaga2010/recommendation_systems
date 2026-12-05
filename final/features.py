import numpy as np
import pandas as pd
from scipy import sparse

from final.retrieval import SCORE_NAMES

FEATURE_NAMES = SCORE_NAMES + [
    "user_reviews", "user_positive_rate", "user_mean_rating", "user_days_since_review",
    "item_reviews", "item_positive_rate", "item_mean_rating", "item_days_since_review", "item_reviews_90d",
    "category_positive_reviews", "category_positive_rate", "category_mean_rating",
    "category_share_of_positive_reviews", "subcategory_share_of_positive_reviews",
    "store_share_of_positive_reviews",
]


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros(len(numerator), dtype=np.float32),
                     where=denominator > 0)


def category_codes(values):
    codes, labels = pd.factorize(values, sort=True)
    return (codes + 1).astype(np.int32), len(labels) + 1


def pair_totals(users, groups, shape, values=None):
    if values is None:
        values = np.ones(len(users), dtype=np.float32)
    return sparse.csr_matrix((values, (users, groups)), shape=shape)


def lookup(matrix, rows, columns):
    return np.asarray(matrix[rows, columns]).ravel()


class FeatureHistory:
    def __init__(self, events, n_users, catalog):
        self.events = events
        self.days = events.day.to_numpy()
        assert (self.days[:-1] <= self.days[1:]).all()
        self.start = 0
        self.cutoff = None
        self.n_users, self.n_items = n_users, len(catalog)
        self.categories, n_categories = category_codes(catalog.category)
        self.subcategories, n_subcategories = category_codes(catalog.subcategory)
        self.stores, n_stores = category_codes(catalog.store)
        self.user_reviews = np.zeros(self.n_users, dtype=np.int32)
        self.item_reviews = np.zeros(self.n_items, dtype=np.int32)
        self.user_positive = np.zeros(self.n_users, dtype=np.int32)
        self.item_positive = np.zeros(self.n_items, dtype=np.int32)
        self.user_rating = np.zeros(self.n_users, dtype=np.float32)
        self.item_rating = np.zeros(self.n_items, dtype=np.float32)
        self.user_last = np.full(self.n_users, -1, dtype=np.int32)
        self.item_last = np.full(self.n_items, -1, dtype=np.int32)
        self.category_reviews = sparse.csr_matrix((self.n_users, n_categories), dtype=np.float32)
        self.category_positive = sparse.csr_matrix((self.n_users, n_categories), dtype=np.float32)
        self.category_ratings = sparse.csr_matrix((self.n_users, n_categories), dtype=np.float32)
        self.subcategory_positive = sparse.csr_matrix((self.n_users, n_subcategories), dtype=np.float32)
        self.store_positive = sparse.csr_matrix((self.n_users, n_stores), dtype=np.float32)

    def advance(self, cutoff):
        if self.cutoff is not None and cutoff < self.cutoff:
            raise ValueError("Снимки истории нужно строить в хронологическом порядке.")
        end = self.days.searchsorted(cutoff)
        batch = self.events.iloc[self.start:end]
        u = batch.user.to_numpy()
        i = batch.item.to_numpy()
        ratings = batch.rating.to_numpy()
        days = batch.day.to_numpy()
        positive = batch.target.to_numpy() > 0
        up, ip = u[positive], i[positive]
        np.add.at(self.user_reviews, u, 1)
        np.add.at(self.item_reviews, i, 1)
        np.add.at(self.user_positive, up, 1)
        np.add.at(self.item_positive, ip, 1)
        np.add.at(self.user_rating, u, ratings)
        np.add.at(self.item_rating, i, ratings)
        np.maximum.at(self.user_last, u, days)
        np.maximum.at(self.item_last, i, days)
        self.category_reviews += pair_totals(u, self.categories[i], self.category_reviews.shape)
        self.category_ratings += pair_totals(u, self.categories[i], self.category_ratings.shape, ratings)
        self.category_positive += pair_totals(up, self.categories[ip], self.category_positive.shape)
        self.subcategory_positive += pair_totals(up, self.subcategories[ip], self.subcategory_positive.shape)
        self.store_positive += pair_totals(up, self.stores[ip], self.store_positive.shape)
        recent_start = self.days.searchsorted(cutoff - 90)
        recent_items = self.events.item.iloc[recent_start:end].to_numpy()
        self.item_recent = np.bincount(recent_items, minlength=self.n_items)
        self.cutoff = cutoff
        self.start = end

    def build(self, users, items, source_scores):
        user_reviews, item_reviews = self.user_reviews[users], self.item_reviews[items]
        user_positive, item_positive = self.user_positive[users], self.item_positive[items]
        category = self.categories[items]
        cat_reviews = lookup(self.category_reviews, users, category)
        cat_positive = lookup(self.category_positive, users, category)
        cat_rating = lookup(self.category_ratings, users, category)
        subcategory_positive = lookup(self.subcategory_positive, users, self.subcategories[items])
        store_positive = lookup(self.store_positive, users, self.stores[items])
        return np.column_stack([
            source_scores,
            user_reviews, ratio(user_positive, user_reviews), ratio(self.user_rating[users], user_reviews),
            np.where(user_reviews, self.cutoff - self.user_last[users], -1),
            item_reviews, ratio(item_positive, item_reviews), ratio(self.item_rating[items], item_reviews),
            np.where(item_reviews, self.cutoff - self.item_last[items], -1), self.item_recent[items],
            cat_positive, ratio(cat_positive, cat_reviews), ratio(cat_rating, cat_reviews),
            ratio(cat_positive, user_positive), ratio(subcategory_positive, user_positive),
            ratio(store_positive, user_positive),
        ]).astype(np.float32, copy=False)
