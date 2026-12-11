
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

BASE = Path(__file__).parent
OUTPUT = BASE / "outputs"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

print("Loading RFM data...")

# 1. CUSTOMER SEGMENTATION

rfm = pd.read_csv(OUTPUT / "rfm.csv")

features = ["Recency", "Frequency", "Monetary"]
X = rfm[features].copy()

# Reduce skewness
X = np.log1p(X.clip(lower=0))

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find best cluster count using silhouette score
print("Evaluating clusters...")

scores = {}

for k in range(2, 7):
    temp_model = KMeans(n_clusters=k, random_state=42, n_init=10)
    temp_labels = temp_model.fit_predict(X_scaled)
    scores[k] = silhouette_score(
        X_scaled, temp_labels,
        sample_size=min(2000, len(X_scaled)),
        random_state=42
    )

best_k = max(scores, key=scores.get)

print("Silhouette scores:", scores)
print("Best number of clusters:", best_k)

# Train final model
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(X_scaled)

# Interpret cluster profiles
profiles = rfm.groupby("Cluster")[features].mean()

# Assign meaningful labels using RFM behavior
labels = {}
remaining = set(profiles.index)

# Highest monetary and frequency with recent purchases
high_score = profiles["Frequency"] / profiles["Frequency"].max() + \
             profiles["Monetary"] / profiles["Monetary"].max() - \
             profiles["Recency"] / profiles["Recency"].max()

high_cluster = high_score.idxmax()
labels[high_cluster] = "High-Value"
remaining.remove(high_cluster)

# Highest recency and relatively low spending/frequency
if remaining:
    risk_score = (
        profiles.loc[list(remaining), "Recency"] /
        profiles["Recency"].max()
        - profiles.loc[list(remaining), "Frequency"] /
        profiles["Frequency"].max()
        - profiles.loc[list(remaining), "Monetary"] /
        profiles["Monetary"].max()
    )
    risk_cluster = risk_score.idxmax()
    labels[risk_cluster] = "At-Risk"
    remaining.remove(risk_cluster)

# Remaining clusters: regular and occasional
if len(remaining) == 2:
    remaining_list = list(remaining)
    value_score = (
        profiles.loc[remaining_list, "Frequency"] /
        profiles["Frequency"].max()
        + profiles.loc[remaining_list, "Monetary"] /
        profiles["Monetary"].max()
    )
    regular_cluster = value_score.idxmax()
    occasional_cluster = value_score.idxmin()

    labels[regular_cluster] = "Regular"
    labels[occasional_cluster] = "Occasional"

elif len(remaining) == 1:
    labels[list(remaining)[0]] = "Regular"

rfm["Segment"] = rfm["Cluster"].map(labels)

# Save customer results and models
rfm.to_csv(OUTPUT / "customer_segments.csv", index=False)

joblib.dump(scaler, MODELS / "scaler.pkl")
joblib.dump(kmeans, MODELS / "kmeans_model.pkl")
joblib.dump(labels, MODELS / "cluster_labels.pkl")

print("\nCustomer Segmentation completed!")
print(rfm["Segment"].value_counts())

# Save cluster evaluation
pd.DataFrame(
    list(scores.items()),
    columns=["Clusters", "Silhouette_Score"]
).to_csv(OUTPUT / "cluster_evaluation.csv", index=False)

# 2. PRODUCT RECOMMENDATION SYSTEM

print("\nBuilding product recommendation model...")

df = pd.read_csv(OUTPUT / "clean_transactions.csv")

# Use CustomerID and Description purchase history
df = df.dropna(subset=["CustomerID", "Description"])
df["Description"] = df["Description"].astype(str).str.strip()

# Encode customers and products
customer_codes, customer_names = pd.factorize(df["CustomerID"])
product_codes, product_names = pd.factorize(df["Description"])

# Create sparse customer-product matrix
matrix = csr_matrix(
    (
        df["Quantity"].values,
        (customer_codes, product_codes)
    ),
    shape=(len(customer_names), len(product_names))
)

# Item-based collaborative filtering
item_matrix = matrix.T.tocsr()

recommendation_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=6
)

recommendation_model.fit(item_matrix)

# Save recommendation model
joblib.dump(recommendation_model, MODELS / "recommendation_model.pkl")
joblib.dump(list(product_names), MODELS / "product_names.pkl")

print("Product Recommendation Model completed!")
print("\nAll Machine Learning models saved successfully!")
print("Project training completed!")
