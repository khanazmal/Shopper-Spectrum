import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Marketing Campaign Planner", page_icon="📢", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
rfm_path = ROOT / "outputs" / "rfm.csv"
segment_path = ROOT / "outputs" / "customer_segments.csv"

st.title("📢 Marketing Campaign Planner")
st.caption("Customer segmentation based marketing strategies")

try:
    rfm = pd.read_csv(rfm_path)
    segments = pd.read_csv(segment_path)

    customer_col = next((c for c in rfm.columns if c.lower().replace("_", "") in ["customerid", "customer"]), None)
    if customer_col is None:
        st.error("Customer ID column not found in RFM data.")
        st.stop()

    if customer_col not in segments.columns:
        segment_customer_col = next((c for c in segments.columns if c.lower().replace("_", "") in ["customerid", "customer"]), None)
        if segment_customer_col:
            segments = segments.rename(columns={segment_customer_col: customer_col})

    data = rfm.merge(segments, on=customer_col, how="left", suffixes=("", "_segment"))

    segment_col = next((c for c in data.columns if any(x in c.lower() for x in ["segment", "cluster"])), None)
    if segment_col is None:
        st.error("Segment/Cluster column not found. Please check customer_segments.csv.")
        st.stop()

    recency_col = next((c for c in data.columns if "recency" in c.lower()), None)
    frequency_col = next((c for c in data.columns if "frequency" in c.lower()), None)
    monetary_col = next((c for c in data.columns if "monetary" in c.lower()), None)

    data[segment_col] = data[segment_col].fillna("Unassigned").astype(str)
    summary = data.groupby(segment_col).agg(
        Customers=(customer_col, "nunique")
    ).reset_index()

    st.subheader("Customer Group Overview")
    st.dataframe(summary, use_container_width=True)

    st.subheader("Recommended Marketing Strategies")
    strategies = {
        "champion": ("VIP rewards, early access and loyalty benefits", "Send exclusive VIP offers"),
        "loyal": ("Loyalty points and referral rewards", "Encourage repeat purchases"),
        "potential": ("Welcome-back coupons and product bundles", "Convert them into regular customers"),
        "new": ("First-purchase discount and welcome email", "Build customer engagement"),
        "at risk": ("Limited-time comeback offer", "Win back inactive customers"),
        "lost": ("Reactivation campaign with special discount", "Try to recover inactive customers"),
        "hibernating": ("Personalized recommendations and comeback coupon", "Re-engage inactive customers"),
        "other": ("Personalized offers based on purchase history", "Test suitable promotions")
    }

    campaign_rows = []
    for _, row in summary.iterrows():
        name = str(row[segment_col])
        key = name.lower()
        match = next((v for k, v in strategies.items() if k in key), strategies["other"])
        campaign_rows.append({
            "Customer Segment": name,
            "Customers": int(row["Customers"]),
            "Suggested Offer": match[0],
            "Campaign Goal": match[1]
        })

    campaigns = pd.DataFrame(campaign_rows)
    st.dataframe(campaigns, use_container_width=True)

    st.download_button(
        "⬇️ Download Marketing Campaign Plan",
        campaigns.to_csv(index=False).encode("utf-8"),
        "marketing_campaign_plan.csv",
        "text/csv"
    )

    st.success("Marketing Campaign Planner is ready!")

except FileNotFoundError:
    st.error("Required CSV files are missing from the outputs folder.")
except Exception as e:
    st.error(f"Could not load campaign planner: {e}")
