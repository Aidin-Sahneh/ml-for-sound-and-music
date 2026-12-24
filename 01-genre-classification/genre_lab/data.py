"""Load the three descriptor tables as (features, genre, song id)."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FILES = {
    "genreall": "GenreAll.csv",
    "30s": "features_30_sec.csv",
    "3s": "features_3_sec.csv",
}
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]


def _read(key, **options):
    path = DATA_DIR / FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, see the Data section of the README")
    return pd.read_csv(path, **options)


def load_genreall():
    """Essentia descriptors, one row per song. The table has no song ids."""
    table = _read("genreall", skipinitialspace=True)
    table.columns = table.columns.str.strip()
    # The table uses the first three letters of each genre.
    genre = table.pop("genre").str.strip().map({name[:3]: name for name in GENRES})
    return table, genre, None


def _load_gtzan(key):
    table = _read(key)
    genre = table.pop("label")
    # blues.00000.wav and blues.00000.3.wav both belong to the song blues.00000
    song = table.pop("filename").str.split(".").str[:2].str.join(".").rename("song")
    return table.drop(columns="length"), genre, song


def load_features_30s():
    """GTZAN descriptors, one row per song."""
    return _load_gtzan("30s")


def load_features_3s():
    """GTZAN descriptors, about ten excerpts of 3 s per song."""
    return _load_gtzan("3s")
