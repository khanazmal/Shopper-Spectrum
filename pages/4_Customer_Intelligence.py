import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Customer Intelligence", page_icon="🧠", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
rfm = pd.read_csv(ROOT / "outputs" / "rfm.csv")

st.title("🧠 Customer Intelligence & Growth Insights")
st.caption("Identify valuable customers and discover growth opportunities")

def find_col(df, name):
    return next((c for c in df.columns if c.lower().replace("_", "") == name.lower().replace("_", "")), None)

customer = find_col(rfm, "CustomerID")
recency = find_col(rfm, "Recency")
frequency = find_col(rfm, "Frequency")
monetary = find_col(rfm, "Monetary")

if not all([customer, recency, frequency, monetary]):
    st.error("Required RFM columns missing. Please check outputs/rfm.csv.")
    st.stop()

df = rfm.copy()
for col in [recency, frequency, monetary]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=[customer, recency, frequency, monetary])

if df.empty:
    st.warning("No customer records available.")
    st.stop()

# Customer value and engagement scores
df["Value Score"] = df[monetary].rank(pct=True) * 100
df["Engagement Score"] = (
    (1 - df[recency].rank(pct=True)) * 50
    + df[frequency].rank(pct=True) * 50
)

def action(row):
    if row["Value Score"] >= 80 and row["Engagement Score"] >= 70:
        return "VIP rewards and loyalty benefits"
    if row[recency] >= df[recency].quantile(0.75):
        return "Send comeback offer"
    if row[frequency] <= df[frequency].quantile(0.25):
        return "Encourage repeat purchases"
    if row["Value Score"] >= 75:
        return "Offer premium products"
    return "Personalized product recommendations"

df["Suggested Action"] = df.apply(action, axis=1)

st.subheader("Customer Business Overview")
a, b, c, d = st.columns(4)
a.metric("Total Customers", f"{df[customer].nunique():,}")
b.metric("Total Customer Value", f"£{df[monetary].sum():,.2f}")
c.metric("Average Frequency", f"{df[frequency].mean():.1f}")
d.metric("Average Recency", f"{df[recency].mean():.1f} days")

st.divider()

st.subheader("Customer Value Distribution")
st.scatter_chart(df, x=frequency, y=monetary)

st.subheader("Suggested Customer Actions")
action_filter = st.selectbox(
    "Filter by suggested action",
    ["All"] + sorted(df["Suggested Action"].unique().tolist())
)

shown = df if action_filter == "All" else df[df["Suggested Action"] == action_filter]

st.dataframe(
    shown[[customer, recency, frequency, monetary, "Value Score", "Engagement Score", "Suggested Action"]]
    .sort_values("Value Score", ascending=False),
    use_container_width=True
)

st.download_button(
    "⬇️ Download Customer Action List",
    shown.to_csv(index=False).encode("utf-8"),
    "customer_growth_action_list.csv",
    "text/csv"
)

st.success("Customer Intelligence page is ready!")
