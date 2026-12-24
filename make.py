import json
import pandas as pd

# Paths
input_files = [
    ("Sports_and_Outdoors_5.json", "Sports and Outdoors"),
    ("Cell_Phones_and_Accessories_5.json", "Cell Phones and Accessories"),
    ("Home_and_Kitchen_5.json", "Home and Kitchen")
]

samples_per_category = 12000   # → 3 × 12000 = 36000 
output_file = "amazon_reviews_dataset.csv"

# ===== PROCESS =====
data = []

for file_path, category in input_files:
    count = 0

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if count >= samples_per_category:
                break

            try:
                obj = json.loads(line)

                review_text = obj.get("reviewText", "").strip()
                rating = obj.get("overall", None)

                if review_text and rating is not None:
                    data.append({
                        "review_text": review_text,
                        "rating": rating,
                        "category": category
                    })
                    count += 1

            except json.JSONDecodeError:
                continue

    print(f"{category}: {count} samples collected")

# ===== FINAL DATASET =====
df = pd.DataFrame(data)
df.to_csv(output_file, index=False)

print(f"\nDataset created: {output_file}")
print(f"Total samples: {len(df)}")