
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Project paths
BASE = Path(__file__).parent
DATA = BASE / "outputs"
MODELS = BASE / "models"

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide"
)

# Load saved models
@st.cache_resource
def load_models():
    scaler = joblib.load(MODELS / "scaler.pkl")
    kmeans = joblib.load(MODELS / "kmeans_model.pkl")
    labels = joblib.load(MODELS / "cluster_labels.pkl")
    recommender = joblib.load(MODELS / "recommendation_model.pkl")
    products = joblib.load(MODELS / "product_names.pkl")
    return scaler, kmeans, labels, recommender, products

# Load project data
@st.cache_data
def load_data():
    customers = pd.read_csv(DATA / "customer_segments.csv")
    transactions = pd.read_csv(
        DATA / "clean_transactions.csv",
        usecols=[
            "InvoiceNo", "Description", "Quantity",
            "UnitPrice", "InvoiceDate", "Country"
        ]
    )
    transactions["InvoiceDate"] = pd.to_datetime(
        transactions["InvoiceDate"]
    )
    transactions["TotalAmount"] = (
        transactions["Quantity"] * transactions["UnitPrice"]
    )
    return customers, transactions

st.title("🛍️ Shopper Spectrum")
st.subheader("Customer Segmentation and Product Recommendation System")
st.write(
    "An AI-powered e-commerce analytics dashboard using "
    "Machine Learning."
)

try:
    scaler, kmeans, labels, recommender, products = load_models()
    customers, transactions = load_data()

except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.info("Please check that your models and outputs folders contain the required files.")
    st.stop()

# Dashboard tabs
tab1, tab2, tab3 = st.tabs([
    "📊 Dashboard",
    "🛒 Product Recommendations",
    "👥 Customer Segmentation"
])

# TAB 1: Dashboard
with tab1:
    st.header("Business Overview")

    total_customers = len(customers)
    total_sales = transactions["TotalAmount"].sum()
    total_products = transactions["Description"].nunique()
    total_countries = transactions["Country"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Total Sales", f"£{total_sales:,.2f}")
    c3.metric("Products", f"{total_products:,}")
    c4.metric("Countries", f"{total_countries:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Segments")
        segment_counts = customers["Segment"].fillna(
            "Unclassified"
        ).value_counts()
        st.bar_chart(segment_counts)

    with right:
        st.subheader("Top 10 Selling Products")
        top_products = (
            transactions.groupby("Description")["Quantity"]
            .sum()
            .nlargest(10)
            .sort_values()
        )
        st.bar_chart(top_products)

    st.subheader("Monthly Sales Trend")
    monthly_sales = (
        transactions.assign(
            Month=transactions["InvoiceDate"].dt.to_period("M").astype(str)
        )
        .groupby("Month")["TotalAmount"]
        .sum()
    )
    st.line_chart(monthly_sales)

    st.subheader("Top 10 Countries by Sales")
    country_sales = (
        transactions.groupby("Country")["TotalAmount"]
        .sum()
        .nlargest(10)
        .sort_values()
    )
    st.bar_chart(country_sales)

# TAB 2: Product Recommendations
with tab2:
    st.header("Product Recommendation System")
    st.write("Select a product to find 5 similar products.")

    product_list = [str(p) for p in products]

    selected_product = st.selectbox(
        "Choose a product",
        product_list
    )

    if st.button("Get Recommendations"):
        try:
            product_index = product_list.index(selected_product)

            # Get similar products using cosine similarity
            query = recommender._fit_X[product_index]
            distances, indices = recommender.kneighbors(
                query, n_neighbors=min(6, len(product_list))
            )

            recommendations = []

            for distance, index in zip(distances[0], indices[0]):
                if index != product_index:
                    recommendations.append({
                        "Recommended Product": product_list[index],
                        "Similarity": f"{(1 - distance) * 100:.2f}%"
                    })

                if len(recommendations) == 5:
                    break

            if recommendations:
                st.success("Top product recommendations:")
                st.dataframe(
                    pd.DataFrame(recommendations),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("No similar products found.")

        except Exception as e:
            st.error(f"Recommendation error: {e}")

# TAB 3: Customer Segmentation
with tab3:
    st.header("Customer Segmentation")
    st.write(
        "Enter customer details to predict the customer's segment."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (days)",
            min_value=0,
            value=30
        )

    with col2:
        frequency = st.number_input(
            "Frequency (transactions)",
            min_value=1,
            value=5
        )

    with col3:
        monetary = st.number_input(
            "Monetary (total spending)",
            min_value=0.0,
            value=1000.0
        )

    if st.button("Predict Customer Segment"):
        try:
            input_data = np.array([[
                recency, frequency, monetary
            ]], dtype=float)

            input_log = np.log1p(input_data)
            input_scaled = scaler.transform(input_log)

            cluster = int(kmeans.predict(input_scaled)[0])
            segment = labels.get(cluster, f"Other Segment (Cluster {cluster})")

            st.success(f"Predicted Customer Segment: {segment}")

            if segment == "High-Value":
                st.write("This customer has high purchasing value.")
            elif segment == "Regular":
                st.write("This customer purchases regularly.")
            elif segment == "Occasional":
                st.write("This customer purchases occasionally.")
            elif segment == "At-Risk":
                st.write("This customer may need a retention offer.")

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()
st.caption("Shopper Spectrum | BCA Machine Learning Project")
