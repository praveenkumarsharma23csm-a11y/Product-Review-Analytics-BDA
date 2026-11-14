import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import joblib
import os

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Product Review Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Product Review Analytics")
st.caption("Big Data Analytics using Hadoop, Hive and Machine Learning")

# -------------------------------
# LOAD DATA AND MODELS
# -------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(
        "dataset/processed/product_reviews_cleaned.csv"
    )

@st.cache_resource
def load_models():
    vectorizer = joblib.load(
        "ml/saved_models/tfidf_vectorizer.pkl"
    )

    lr_model = joblib.load(
        "ml/saved_models/logistic_regression.pkl"
    )

    nb_model = joblib.load(
        "ml/saved_models/naive_bayes.pkl"
    )

    kmeans = joblib.load(
        "ml/saved_models/kmeans.pkl"
    )

    svd = joblib.load(
        "ml/saved_models/svd.pkl"
    )

    return vectorizer, lr_model, nb_model, kmeans, svd

@st.cache_data
def load_results():
    with open(
        "ml/saved_models/model_results.json"
    ) as file:
        return json.load(file)

try:
    df = load_data()
    vectorizer, lr_model, nb_model, kmeans, svd = load_models()
    results = load_results()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Analytics Dashboard",
        "ML Model Evaluation",
        "Sentiment Prediction"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("Models loaded successfully")
st.sidebar.write("Dataset: Amazon Product Reviews")
st.sidebar.write(f"Total reviews: {len(df):,}")

# -------------------------------
# PAGE 1: ANALYTICS
# -------------------------------

if page == "Analytics Dashboard":

    st.header("Product Review Analytics")

    total_reviews = len(df)
    average_rating = df["rating"].mean()
    total_brands = df["brand"].nunique()

    positive = (df["sentiment"] == "Positive").sum()
    negative = (df["sentiment"] == "Negative").sum()
    neutral = (df["sentiment"] == "Neutral").sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Reviews", f"{total_reviews:,}")
    col2.metric("Average Rating", f"{average_rating:.2f}/5")
    col3.metric("Total Brands", f"{total_brands:,}")
    col4.metric("Positive Reviews", f"{positive:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Sentiment Distribution")

        sentiment_counts = df["sentiment"].value_counts()

        fig, ax = plt.subplots()
        sentiment_counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Number of Reviews")
        ax.set_title("Customer Sentiment Distribution")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Rating Distribution")

        rating_counts = df["rating"].value_counts().sort_index()

        fig, ax = plt.subplots()

        rating_counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Rating")
        ax.set_ylabel("Number of Reviews")
        ax.set_title("Customer Rating Distribution")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("Top 10 Brands by Review Count")

    top_brands = (
        df.groupby("brand")
        .size()
        .sort_values(ascending=False)
        .head(10)
    )

    st.bar_chart(top_brands)

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Sentiment Summary")

    summary = pd.DataFrame({
        "Sentiment": ["Positive", "Neutral", "Negative"],
        "Reviews": [positive, neutral, negative]
    })

    summary["Percentage"] = (
        summary["Reviews"] / total_reviews * 100
    ).round(2)

    st.dataframe(summary, use_container_width=True)

# -------------------------------
# PAGE 2: MODEL EVALUATION
# -------------------------------

elif page == "ML Model Evaluation":

    st.header("Machine Learning Model Evaluation")

    st.write(
        "Comparison of supervised learning algorithms "
        "using the test dataset."
    )

    model_names = [
        "Logistic Regression",
        "Multinomial Naive Bayes"
    ]

    metric_data = []

    for name in model_names:

        result = results[name]

        metric_data.append({
            "Model": name,
            "Accuracy": round(result["accuracy"] * 100, 2),
            "Precision": round(result["precision"] * 100, 2),
            "Recall": round(result["recall"] * 100, 2),
            "F1 Score": round(result["f1_score"] * 100, 2)
        })

    metrics_df = pd.DataFrame(metric_data)

    st.subheader("Model Performance Comparison")

    st.dataframe(metrics_df, use_container_width=True)

    st.bar_chart(
        metrics_df.set_index("Model")[
            ["Accuracy", "Precision", "Recall", "F1 Score"]
        ]
    )

    st.divider()

    st.subheader("Confusion Matrix")

    selected_model = st.selectbox(
        "Choose Model",
        model_names
    )

    confusion = np.array(
        results[selected_model]["confusion_matrix"]
    )

    labels = ["Negative", "Neutral", "Positive"]

    fig, ax = plt.subplots()

    image = ax.imshow(confusion, interpolation="nearest")

    ax.set_title(selected_model + " Confusion Matrix")
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, confusion[i, j],
                ha="center",
                va="center"
            )

    fig.colorbar(image)
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Unsupervised Learning - K-Means")

    cluster_data = results["K-Means"]["clusters"]

    cluster_df = pd.DataFrame({
        "Cluster": list(cluster_data.keys()),
        "Reviews": list(cluster_data.values())
    })

    st.bar_chart(
        cluster_df.set_index("Cluster")
    )

    st.write(
        "Explained variance by SVD:",
        round(
            results["K-Means"]["explained_variance"] * 100,
            2
        ),
        "%"
    )

    st.info(
        "K-Means discovers groups of similar reviews. "
        "These clusters are not automatically sentiment labels."
    )

# -------------------------------
# PAGE 3: SENTIMENT PREDICTION
# -------------------------------

elif page == "Sentiment Prediction":

    st.header("Customer Review Sentiment Prediction")

    st.write(
        "Predict whether a customer review is Positive, "
        "Negative or Neutral."
    )

    model_choice = st.selectbox(
        "Select Prediction Model",
        [
            "Logistic Regression",
            "Multinomial Naive Bayes"
        ]
    )

    selected_model = (
        lr_model
        if model_choice == "Logistic Regression"
        else nb_model
    )

    st.subheader("Single Review Prediction")

    review = st.text_area(
        "Enter a customer review:",
        placeholder="Example: This product is excellent and works perfectly!"
    )

    if st.button("Predict Sentiment"):

        if review.strip():

            transformed = vectorizer.transform([review])

            prediction = selected_model.predict(transformed)[0]

            st.success(f"Predicted Sentiment: {prediction}")

            if hasattr(selected_model, "predict_proba"):

                probabilities = selected_model.predict_proba(
                    transformed
                )[0]

                probability_df = pd.DataFrame({
                    "Sentiment": selected_model.classes_,
                    "Probability (%)": (
                        probabilities * 100
                    ).round(2)
                })

                st.dataframe(
                    probability_df,
                    use_container_width=True
                )

        else:
            st.warning("Please enter a review first.")

    st.divider()

    st.subheader("Batch Review Prediction")

    uploaded_file = st.file_uploader(
        "Upload a CSV file containing a review_text column",
        type=["csv"]
    )

    if uploaded_file is not None:

        input_df = pd.read_csv(uploaded_file)

        if "review_text" not in input_df.columns:

            st.error(
                "CSV must contain a column named 'review_text'."
            )

        else:

            if st.button("Predict Uploaded Reviews"):

                input_text = input_df[
                    "review_text"
                ].fillna("").astype(str)

                transformed = vectorizer.transform(input_text)

                predictions = selected_model.predict(
                    transformed
                )

                input_df["predicted_sentiment"] = predictions

                st.subheader("Prediction Results")

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

                csv_data = input_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv"
                )

st.sidebar.markdown("---")
st.sidebar.caption("Product Review Analytics Project")
st.sidebar.caption("Hadoop + Hive + Machine Learning")
