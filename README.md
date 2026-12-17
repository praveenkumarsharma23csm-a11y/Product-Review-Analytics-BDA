# 🛒 Product Review Analytics and Sentiment Analysis

### Big Data Analytics Project

**Developed by:** Praveen Kumar Sharma  
**Department:** Computer Science and Engineering (Artificial Intelligence & Machine Learning)

---

## 📌 1. Project Overview

Product Review Analytics is a Big Data Analytics project that analyzes Amazon product customer reviews to understand customer opinions, product feedback, and sentiment patterns.

The project uses Python for data preprocessing, Hadoop HDFS for distributed storage, Hadoop MapReduce for large-scale data processing, Apache Hive for data querying and analysis, Machine Learning algorithms for sentiment analysis, and Streamlit for interactive visualization.

The main goal is to convert raw customer reviews into meaningful insights that can help understand customer satisfaction and product performance.

## 🎯 2. Project Objectives

- Analyze large volumes of Amazon product reviews.
- Clean and preprocess raw review data.
- Store and process datasets using Hadoop HDFS.
- Perform sentiment aggregation using Hadoop MapReduce.
- Analyze review information using Apache Hive.
- Apply Machine Learning algorithms for sentiment classification.
- Display analytical results through an interactive dashboard.

## 📂 3. Dataset Information

| Attribute | Details |
|---|---|
| Dataset Name | Datafiniti Amazon Consumer Reviews |
| Raw Dataset | 1429_1.csv |
| Raw Records | 34,660 |
| Cleaned Records | 34,624 |
| Cleaned Columns | 7 |
| Data Type | Customer product reviews |
| Main Target | Sentiment |

### Dataset Features

The cleaned dataset contains:

- `product_name` – Product name.
- `brand` – Product brand.
- `review_date` – Date of review.
- `rating` – Customer rating.
- `review_text` – Original review.
- `cleaned_text` – Processed review text.
- `sentiment` – Sentiment category.

## 🛠️ 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data processing and analysis |
| Pandas | Dataset manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Hadoop HDFS | Distributed data storage |
| Hadoop MapReduce | Distributed processing |
| Apache Hive | SQL-based data analysis |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Multinomial Naive Bayes | Sentiment classification |
| K-Means | Clustering |
| Streamlit | Interactive dashboard |
| Matplotlib | Data visualization |

## 🏗️ 5. Project Architecture

The project follows the workflow below:

1. **Dataset Collection:** Collect Amazon product review data.
2. **Data Preprocessing:** Remove unnecessary data, clean review text, and generate sentiment labels.
3. **HDFS Storage:** Upload the cleaned dataset into Hadoop Distributed File System.
4. **MapReduce Processing:**


---

# 📸 18. Project Results and Screenshots

## 1. Dataset Loading
![Dataset Loading](screenshots/01_dataset.png)

## 2. Data Preprocessing
![Data Preprocessing](screenshots/02_preprocessing.png)

## 3. Hadoop HDFS Upload
> *Not captured in this environment: Hadoop (`hdfs`) is not installed locally.*

## 4. Hadoop MapReduce Output
*(Executed locally using Python streaming: `mapper.py` | `sort` | `reducer.py`)*

![MapReduce Results](screenshots/04_mapreduce_output.png)

## 5. Apache Hive Execution
> *Not captured in this environment: Apache Hive (`hive`) is not installed locally.*

## 6. Machine Learning Evaluation
![Machine Learning Results](screenshots/06_ml_evaluation.png)

## 7. Streamlit Dashboard
![Streamlit Dashboard](screenshots/07_dashboard.png)

## 8. Dashboard Visualizations
![Dashboard Charts](screenshots/08_dashboard_charts.png)
