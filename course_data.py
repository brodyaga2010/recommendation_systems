import shutil
import ssl
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import certifi
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
KION_URL = "https://storage.yandexcloud.net/datasouls-ods/materials/7952fa0d/recsys_course.zip"
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def copy_to_path(stream, target):
    file = NamedTemporaryFile(dir=target.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            shutil.copyfileobj(stream, file)
        try:
            temporary.replace(target)
        except PermissionError:
            if not target.is_file():
                raise
    finally:
        temporary.unlink(missing_ok=True)


def prepare_archive(url, archive_name, members):
    DATA.mkdir(exist_ok=True)
    missing = [name for name in members if not (DATA / name).is_file()]
    if not missing:
        return DATA

    archive = DATA / archive_name
    if not archive.is_file():
        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(url, timeout=90, context=context) as stream:
            copy_to_path(stream, archive)

    with ZipFile(archive) as zipped:
        for name in missing:
            target = DATA / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(name) as stream:
                copy_to_path(stream, target)
    return DATA


def load_kion():
    data = prepare_archive(KION_URL, "recsys_course.zip", ("interactions.csv", "items.csv"))
    return pd.read_csv(
        data / "interactions.csv", usecols=["user_id", "item_id", "last_watch_dt"],
        dtype={"user_id": "int32", "item_id": "int32"}, parse_dates=["last_watch_dt"],
    )


def load_movielens():
    data = prepare_archive(
        MOVIELENS_URL, "ml-1m.zip", ("ml-1m/ratings.dat", "ml-1m/movies.dat"),
    )
    return data / "ml-1m"
