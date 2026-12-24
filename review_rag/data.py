"""Load the reviews and split them. The split is fixed, so training never sees the test reviews."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def load_reviews(root: Path = ROOT) -> pd.DataFrame:
    return pd.read_csv(root / "data/reviews.csv").drop_duplicates(ignore_index=True)


def split(reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70% train, 15% validation, 15% test."""
    train, rest = train_test_split(reviews, test_size=0.3, random_state=SEED, stratify=reviews.rating)
    validation, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=rest.rating)
    return train, validation, test
