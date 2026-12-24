"""Check that the data tables are in place."""

from .data import DATA_DIR, FILES


def check_raw_data():
    """Return {file name: exists} for the three tables."""
    return {name: (DATA_DIR / name).exists() for name in FILES.values()}
