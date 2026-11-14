import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Create model storage directory
os.makedirs("ml/saved_models", exist_ok=True)

# 1. Load dataset
print("\nLoading product review dataset...")

df = pd.read_csv("dataset/processed/product_reviews_cleaned.csv")

X = df["cleaned_text"].astype(str)
y = df["sentiment"]

print("Total reviews:", len(df))

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 3. Convert text into numerical features using TF-IDF
print("\nApplying TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF completed!")
print("Number of features:", X_train_tfidf.shape[1])

# 4. Calculate balanced sample weights
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# 5. Logistic Regression
print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=500,
    class_weight="balanced",
    random_state=42
)

lr_model.fit(X_train_tfidf, y_train)

lr_predictions = lr_model.predict(X_test_tfidf)

# 6. Multinomial Naive Bayes
print("\nTraining Multinomial Naive Bayes...")

nb_model = MultinomialNB()

nb_model.fit(
    X_train_tfidf,
    y_train,
    sample_weight=sample_weights
)

nb_predictions = nb_model.predict(X_test_tfidf)

# 7. Evaluate models
results = {}

models = {
    "Logistic Regression": (lr_model, lr_predictions),
    "Multinomial Naive Bayes": (nb_model, nb_predictions)
}

for name, (model, predictions) in models.items():

    print("\n------------------------------")
    print(name)
    print("------------------------------")

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    results[name] = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": confusion_matrix(
            y_test, predictions,
            labels=["Negative", "Neutral", "Positive"]
        ).tolist(),
        "classification_report": classification_report(
            y_test, predictions, zero_division=0, output_dict=True
        )
    }

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

# 8. Save supervised models
joblib.dump(vectorizer, "ml/saved_models/tfidf_vectorizer.pkl")
joblib.dump(lr_model, "ml/saved_models/logistic_regression.pkl")
joblib.dump(nb_model, "ml/saved_models/naive_bayes.pkl")

# 9. Unsupervised learning using K-Means
print("\nTraining K-Means clustering...")

# Convert reviews into a smaller numerical representation
all_tfidf = vectorizer.transform(X)

svd = TruncatedSVD(
    n_components=50,
    random_state=42
)

X_reduced = svd.fit_transform(all_tfidf)

kmeans = MiniBatchKMeans(
    n_clusters=3,
    random_state=42,
    batch_size=1024,
    n_init=5
)

clusters = kmeans.fit_predict(X_reduced)

cluster_counts = pd.Series(clusters).value_counts().sort_index()

print("\nK-Means cluster distribution:")
print(cluster_counts)

# Save clustering models
joblib.dump(svd, "ml/saved_models/svd.pkl")
joblib.dump(kmeans, "ml/saved_models/kmeans.pkl")

results["K-Means"] = {
    "clusters": {
        str(index): int(count)
        for index, count in cluster_counts.items()
    },
    "explained_variance": float(
        svd.explained_variance_ratio_.sum()
    )
}

# 10. Save evaluation results
with open("ml/saved_models/model_results.json", "w") as file:
    json.dump(results, file, indent=4)

print("\n================================")
print("ALL MODELS TRAINED SUCCESSFULLY!")
print("================================")

print("\nSaved model files:")
print(os.listdir("ml/saved_models"))
