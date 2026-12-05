import gzip
import json
import ssl
from pathlib import Path
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd
from scipy import sparse

from course_data import copy_to_path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "amazon_video_games"
SOURCE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
RATINGS_URL = f"{SOURCE}/benchmark/0core/rating_only/Video_Games.csv.gz"
CATALOG_URL = f"{SOURCE}/raw/meta_categories/meta_Video_Games.jsonl.gz"


def fetch_file(url, directory, filename=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (filename or url.rsplit("/", 1)[-1])
    if not path.is_file():
        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(url, timeout=90, context=context) as stream:
            copy_to_path(stream, path)
    return path


def load_catalog(path, item_ids):
    requested = set(item_ids)
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            asin = item["parent_asin"]
            if asin not in requested:
                continue
            categories = item.get("categories") or []
            if categories and categories[0].strip().lower() == "video games":
                categories = categories[1:]
            records.append({
                "parent_asin": asin,
                "title": item.get("title"),
                "category": categories[0] if categories else None,
                "subcategory": categories[-1] if categories else None,
                "store": item.get("store"),
            })
    catalog = pd.DataFrame(records).drop_duplicates("parent_asin").set_index("parent_asin")
    return catalog.reindex(item_ids)


def load_events(path=DATA_DIR):
    reviews = pd.read_csv(fetch_file(RATINGS_URL, path, "Video_Games_full.csv.gz"), dtype={"rating": np.float32})
    reviews.sort_values("timestamp", kind="stable", inplace=True, ignore_index=True)
    assert reviews.rating.between(1, 5).all()
    reviews.drop_duplicates(["user_id", "parent_asin"], keep="first", inplace=True, ignore_index=True)
    users, user_ids = pd.factorize(reviews.pop("user_id"), sort=True)
    items, item_ids = pd.factorize(reviews.pop("parent_asin"), sort=True)
    catalog = load_catalog(fetch_file(CATALOG_URL, path), item_ids)
    events = pd.DataFrame({
        "user": users.astype(np.int32),
        "item": items.astype(np.int32),
        "day": (reviews.pop("timestamp").to_numpy() // 86_400_000).astype(np.int32),
        "rating": reviews.rating,
        "target": reviews.rating.ge(4).astype(np.int8),
    })
    return events, np.asarray(user_ids), catalog


def day_index(date):
    return int(np.datetime64(date, "D").astype(np.int32))


def day_date(day):
    return str(np.datetime64(int(day), "D"))


def event_matrix(events, shape, values):
    return sparse.csr_matrix((values, (events.user.to_numpy(), events.item.to_numpy())), shape=shape)


class ItemHistory:
    def __init__(self, events, shape):
        earliest = events.drop_duplicates(["user", "item"], keep="first")
        self.matrix = event_matrix(earliest, shape, earliest.day.to_numpy())

    def seen_before(self, users, cutoff):
        seen = self.matrix[users]
        seen.data[seen.data >= cutoff] = 0
        seen.eliminate_zeros()
        return seen
