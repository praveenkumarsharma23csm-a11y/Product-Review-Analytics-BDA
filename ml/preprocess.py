import pandas as pd
import re
import os

# Load original dataset
input_file = "dataset/raw/1429_1.csv"

df = pd.read_csv(input_file, low_memory=False)

print("Original dataset shape:", df.shape)

# Select useful columns
df = df[
    [
        "name",
        "brand",
        "reviews.date",
        "reviews.rating",
        "reviews.text"
    ]
].copy()

# Remove records with missing ratings or review text
df = df.dropna(subset=["reviews.rating", "reviews.text"])

# Keep only valid ratings from 1 to 5
df["reviews.rating"] = pd.to_numeric(
    df["reviews.rating"], errors="coerce"
)

df = df[df["reviews.rating"].between(1, 5)]

# Clean review text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["cleaned_text"] = df["reviews.text"].apply(clean_text)

# Remove empty reviews after cleaning
df = df[df["cleaned_text"] != ""]

# Create sentiment labels
def get_sentiment(rating):
    if rating <= 2:
        return "Negative"
    elif rating == 3:
        return "Neutral"
    else:
        return "Positive"

df["sentiment"] = df["reviews.rating"].apply(get_sentiment)

# Rename columns
df = df.rename(columns={
    "name": "product_name",
    "brand": "brand",
    "reviews.date": "review_date",
    "reviews.rating": "rating",
    "reviews.text": "review_text"
})

# Keep required columns
df = df[
    [
        "product_name",
        "brand",
        "review_date",
        "rating",
        "review_text",
        "cleaned_text",
        "sentiment"
    ]
]

# Save cleaned dataset
output_file = "dataset/processed/product_reviews_cleaned.csv"

os.makedirs("dataset/processed", exist_ok=True)

df.to_csv(output_file, index=False)

print("\nPreprocessing completed!")
print("Cleaned dataset shape:", df.shape)

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nSaved file:", output_file)
