import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Sales Analytics", page_icon="📊", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "outputs" / "clean_transactions.csv"

st.title("📊 Professional Sales Analytics")
st.caption("Explore revenue, products, countries and monthly sales trends")

try:
    df = pd.read_csv(FILE)

    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    country_col = next((c for c in df.columns if "country" in c.lower()), None)
    product_col = next((c for c in df.columns if c.lower() in ["description", "product", "product_name"]), None)
    quantity_col = next((c for c in df.columns if "quantity" in c.lower()), None)
    price_col = next((c for c in df.columns if c.lower() in ["unitprice", "unit_price", "price"]), None)
    revenue_col = next((c for c in df.columns if c.lower() in ["totalprice", "total_price", "revenue", "sales"]), None)

    if revenue_col:
        df["_Revenue"] = pd.to_numeric(df[revenue_col], errors="coerce").fillna(0)
    elif quantity_col and price_col:
        df["_Revenue"] = (
            pd.to_numeric(df[quantity_col], errors="coerce").fillna(0) *
            pd.to_numeric(df[price_col], errors="coerce").fillna(0)
        )
    else:
        st.error("Sales amount columns not found in clean_transactions.csv.")
        st.stop()

    if quantity_col:
        df[quantity_col] = pd.to_numeric(df[quantity_col], errors="coerce").fillna(0)

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])

    st.sidebar.header("Analytics Filters")

    if country_col:
        countries = sorted(df[country_col].dropna().astype(str).unique())
        selected = st.sidebar.multiselect("Select Countries", countries, default=countries)
        df = df[df[country_col].astype(str).isin(selected)]

    if date_col and not df.empty:
        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date()
        dates = st.sidebar.date_input("Date Range", value=(min_date, max_date))
        if isinstance(dates, tuple) and len(dates) == 2:
            df = df[df[date_col].dt.date.between(dates[0], dates[1])]

    if df.empty:
        st.warning("No data available for these filters.")
        st.stop()

    revenue = df["_Revenue"].sum()
    orders = df["InvoiceNo"].nunique() if "InvoiceNo" in df.columns else len(df)
    products = df[product_col].nunique() if product_col else 0
    customers = df["CustomerID"].nunique() if "CustomerID" in df.columns else 0

    a, b, c, d = st.columns(4)
    a.metric("Total Revenue", f"£{revenue:,.2f}")
    b.metric("Orders", f"{orders:,}")
    c.metric("Products", f"{products:,}")
    d.metric("Customers", f"{customers:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Monthly Revenue Trend")
        if date_col:
            monthly = df.set_index(date_col).resample("MS")["_Revenue"].sum()
            st.line_chart(monthly)
        else:
            st.info("Date column not available.")

    with right:
        st.subheader("Top 10 Products")
        if product_col:
            top = df.groupby(product_col)["_Revenue"].sum().nlargest(10).sort_values()
            st.bar_chart(top)
        else:
            st.info("Product column not available.")

    left, right = st.columns(2)

    with left:
        st.subheader("Revenue by Country")
        if country_col:
            country_sales = df.groupby(country_col)["_Revenue"].sum().nlargest(10).sort_values()
            st.bar_chart(country_sales)
        else:
            st.info("Country column not available.")

    with right:
        st.subheader("Quantity Sold")
        if product_col and quantity_col:
            qty = df.groupby(product_col)[quantity_col].sum().nlargest(10).sort_values()
            st.bar_chart(qty)
        else:
            st.info("Quantity or product column not available.")

    st.subheader("Filtered Sales Data")
    st.dataframe(df.head(500), use_container_width=True)

    st.download_button(
        "Download Sales Report CSV",
        df.to_csv(index=False).encode("utf-8"),
        "shopper_spectrum_sales_report.csv",
        "text/csv"
    )

    st.success("Sales Analytics loaded successfully!")

except FileNotFoundError:
    st.error("clean_transactions.csv not found in outputs folder.")
except Exception as e:
    st.error(f"Analytics error: {e}")
