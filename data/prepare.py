"""Build data/reviews.csv from the Amazon 5-core review files (jmcauley.ucsd.edu/data/amazon).

Put the three JSON files in data/ first.
"""
import json
from itertools import islice
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
FILES = {
    "Sports_and_Outdoors_5.json": "Sports and Outdoors",
    "Cell_Phones_and_Accessories_5.json": "Cell Phones and Accessories",
    "Home_and_Kitchen_5.json": "Home and Kitchen",
}
PER_CATEGORY = 12_000


def reviews(filename: str, category: str):
    with open(HERE / filename, encoding="utf-8") as file:
        for line in file:
            review = json.loads(line)
            text = review.get("reviewText", "").strip()
            if text:
                yield {"review_text": text, "rating": review["overall"], "category": category}


if __name__ == "__main__":
    rows = [row for name, category in FILES.items() for row in islice(reviews(name, category), PER_CATEGORY)]
    pd.DataFrame(rows).to_csv(HERE / "reviews.csv", index=False)
