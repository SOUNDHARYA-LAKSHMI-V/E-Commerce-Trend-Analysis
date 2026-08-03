"""
dashboard.py
------------
Step 9: DASHBOARD & VISUALIZATION
Interactive Streamlit dashboard for the E-Commerce Analytics Flow:
  Trend Analysis + Customer Segmentation + Behavioral Analysis

Run:
    streamlit run dashboard.py

Prerequisite: run generate_dataset.py then analytics_pipeline.py first
(or just run this file — it will auto-run them if outputs are missing).
"""

import os
import subprocess
import sys
import json
import traceback

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from google import genai
    from google.genai import types
    from pydantic import BaseModel, Field
    from typing import List
    
    HAS_GENAI = True
    
    class AIRecommendations(BaseModel):
        revenue_trend: str = Field(description="Insight on monthly revenue trend, citing specific months and growth/decline.")
        order_volume_trend: str = Field(description="Insight on order volume trends month-over-month.")
        weekday_revenue: str = Field(description="Insight on weekdays generating highest revenue and promotional timing.")
        category_trend: str = Field(description="Insight on category monthly sales trend and product inventory planning.")
        new_customer_growth: str = Field(description="Insight on customer acquisition rate trend.")
        quarterly_trend: str = Field(description="Insight on quarterly seasonality and festival impact.")
        largest_segment: str = Field(description="Insight on segment sizes and customer base protection.")
        highest_spend_profile: str = Field(description="Strategy for VIP treatment and upselling to high-spending segments.")
        segment_profile_summary: str = Field(description="Insight on segment profile metrics for marketing budget allocation.")
        recency_distribution: str = Field(description="Action plan based on the recency distribution of segments.")
        frequency_distribution: str = Field(description="Action plan based on purchase frequency distribution of segments.")
        monetary_distribution: str = Field(description="Action plan based on monetary value distribution of segments.")
        clustering_elbow: str = Field(description="Evaluation of segment stability and recommended modeling cadence.")
        highest_aov_segment: str = Field(description="Upsell strategy for the highest Average Order Value segment.")
        highest_discount_usage: str = Field(description="Strategy for discounting without eroding margin for price-sensitive segments.")
        highest_return_rate: str = Field(description="Optimization strategy to reduce returns for the high return rate segment.")
        most_diverse_segment: str = Field(description="Cross-sell strategy for the segment with the highest category diversity.")
        preferred_category: str = Field(description="Localization or catalog strategy for the segment's preferred category.")
        weekday_purchase_pattern: str = Field(description="Insight on peak purchase day and timing for push notifications/campaigns.")
        radar_comparison: str = Field(description="High-level comparison across segments to prioritize retention.")
        revenue_contribution: str = Field(description="Investment allocation suggestion comparing customer share vs revenue contribution.")
        conclusions: List[str] = Field(description="5 to 7 high-level business conclusions and recommended actions.")

    @st.cache_data
    def get_ai_recommendations(summary_data_json: str, api_key: str):
        if not api_key:
            return None
        try:
            client = genai.Client(api_key=api_key)
            prompt = f"""
Analyze the following e-commerce analytics summary statistics representing the currently filtered view of the dataset:
{summary_data_json}

Your task is to provide expert business insights and actionable suggestions for each chart, distribution, and section of our dashboard.
Each recommendation should be concise, professional, data-driven, and refer to actual metrics from the provided summary.
Do not use generic suggestions; instead, name specific segments, categories, time periods, and values.

Format your response strictly matching the requested JSON schema.
"""
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=AIRecommendations,
                    temperature=0.2,
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            traceback.print_exc()
            return None

except ImportError:
    HAS_GENAI = False
    AIRecommendations = None
    
    def get_ai_recommendations(summary_data_json, api_key):
        return None


def resolve_api_key(secrets=None, env=None):
    env = os.environ if env is None else env
    secrets = {} if secrets is None else secrets

    def read_from_mapping(mapping, key):
        if mapping is None:
            return None
        if hasattr(mapping, "get"):
            try:
                return mapping.get(key)
            except Exception:
                return None
        return None

    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = env.get(key) if hasattr(env, "get") else None
        if value:
            return value
        value = read_from_mapping(secrets, key)
        if value:
            return value

    if hasattr(secrets, "get"):
        for key in ("api_key", "google_api_key"):
            value = read_from_mapping(secrets, key)
            if value:
                return value

    return None


# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="E-Commerce Analytics Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CUSTOM CSS (Amazon-style filter sidebar)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }
    .sidebar-header {
        border-bottom: 2px solid #ff9900;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }
    .sidebar-header h2 {
        color: #ff9900 !important;
        margin: 0 !important;
        font-size: 1.3rem;
        letter-spacing: 0.5px;
    }
    .stApp, .stApp .stMarkdown, .stApp .stTextInput label, .stApp .stSelectbox label,
    .stApp .stSlider label, .stApp .stDataFrame, .stApp .stMetric, .stApp .stButton button,
    .stApp .stTabs [role="tab"], .stApp .stExpander .streamlit-expanderHeader {
        font-family: 'Inter', sans-serif !important;
    }
    .recommendation-card {
        display: flex;
        gap: 0.7rem;
        align-items: flex-start;
        padding: 0.8rem 0.95rem;
        border-radius: 10px;
        margin: 0.6rem 0 0.9rem 0;
        border: 1px solid #e5e7eb;
        background: linear-gradient(135deg, rgba(59,130,246,0.06), rgba(255,255,255,0.95));
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        line-height: 1.5;
    }
    .recommendation-card.info {
        border-left: 4px solid #3b82f6;
    }
    .recommendation-card.success {
        border-left: 4px solid #10b981;
        background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(255,255,255,0.95));
    }
    .recommendation-card.warning {
        border-left: 4px solid #f59e0b;
        background: linear-gradient(135deg, rgba(245,158,11,0.1), rgba(255,255,255,0.95));
    }
    .recommendation-icon {
        font-size: 1rem;
        margin-top: 0.15rem;
    }
    .filter-count-badge {
        display: inline-block;
        background: #ff9900;
        color: #131921;
        padding: 3px 12px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-top: 0.5rem;
    }
    .filter-summary-bar {
        background: linear-gradient(135deg, rgba(255,153,0,0.12), rgba(255,153,0,0.04));
        border-left: 4px solid #ff9900;
        border-radius: 0 8px 8px 0;
        padding: 10px 16px;
        margin: 4px 0 12px 0;
        font-size: 0.9rem;
    }
    section[data-testid="stSidebar"] .stExpander {
        border-radius: 8px;
        margin-bottom: 2px;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")

# Auto-generate data/run pipeline if this is a fresh clone
if not os.path.exists(os.path.join(DATA_DIR, "orders.csv")):
    with st.spinner("First run detected: generating synthetic dataset..."):
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "generate_dataset.py")], check=True, cwd=BASE_DIR)
if not os.path.exists(os.path.join(OUT_DIR, "summary.json")):
    with st.spinner("Running analytics pipeline (cleaning, RFM, clustering, trends)..."):
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "analytics_pipeline.py")], check=True, cwd=BASE_DIR)


# ---------------------------------------------------------------------------
# LOAD DATA (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_all():
    orders = pd.read_csv(f"{DATA_DIR}/orders.csv", parse_dates=["order_date"])
    customers = pd.read_csv(f"{DATA_DIR}/customers.csv").drop_duplicates(subset="customer_id")
    # Merge customer demographics into orders for sidebar filtering
    orders = orders.merge(
        customers[["customer_id", "gender", "state", "city"]],
        on="customer_id", how="left"
    )
    orders["is_returned"] = orders["order_status"].eq("Returned")
    features = pd.read_csv(f"{OUT_DIR}/customer_features_segmented.csv")
    segment_summary = pd.read_csv(f"{OUT_DIR}/segment_summary.csv")
    monthly_trend = pd.read_csv(f"{OUT_DIR}/monthly_trend.csv")
    weekday_trend = pd.read_csv(f"{OUT_DIR}/weekday_trend.csv")
    category_monthly_trend = pd.read_csv(f"{OUT_DIR}/category_monthly_trend.csv")
    new_customers_trend = pd.read_csv(f"{OUT_DIR}/new_customers_trend.csv")
    quarterly_trend = pd.read_csv(f"{OUT_DIR}/quarterly_trend.csv")
    with open(f"{OUT_DIR}/summary.json") as f:
        summary = json.load(f)
    return (orders, features, segment_summary, monthly_trend, weekday_trend,
            category_monthly_trend, new_customers_trend, quarterly_trend, summary)


(orders, features, segment_summary, monthly_trend, weekday_trend,
 category_monthly_trend, new_customers_trend, quarterly_trend, summary) = load_all()

SEGMENT_COLORS = {
    "High Value Customers": "#10b981",
    "New Customers": "#3b82f6",
    "Price Sensitive Customers": "#f59e0b",
    "Occasional Buyers": "#8b5cf6",
    "At Risk / Inactive Customers": "#ef4444",
}


# ---------------------------------------------------------------------------
# CUSTOM PREMIUM PLOTLY THEME
# ---------------------------------------------------------------------------
def apply_custom_theme(fig):
    fig.update_layout(
        font=dict(family="Inter, Roboto, sans-serif", size=13, color="#4b5563"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor="rgba(17, 24, 39, 0.95)",
            font_size=14,
            font_family="Inter, Roboto, sans-serif",
            font_color="white",
            bordercolor="rgba(0,0,0,0)"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.05,
            xanchor="right",
            x=1,
            title_text=""
        ),
        colorway=["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#ec4899", "#14b8a6"]
    )
    
    try:
        fig.update_xaxes(
            showgrid=False,
            showline=True,
            linecolor="#e5e7eb",
            tickcolor="#e5e7eb",
            zeroline=False,
            title_font=dict(size=14, color="#374151")
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="#e5e7eb",
            gridwidth=1,
            griddash="dot",
            zeroline=False,
            showline=False,
            title_font=dict(size=14, color="#374151")
        )
    except:
        pass
    
    if hasattr(fig, 'data'):
        for trace in fig.data:
            if getattr(trace, 'type', '') == 'bar':
                if hasattr(trace, 'marker'):
                    if hasattr(trace.marker, 'line'):
                        trace.marker.line.width = 0
                trace.opacity = 0.9
            elif getattr(trace, 'type', '') == 'scatter':
                if hasattr(trace, 'line'):
                    trace.line.width = 3
                if hasattr(trace, 'mode') and trace.mode and 'markers' in trace.mode:
                    if hasattr(trace, 'marker'):
                        trace.marker.size = 8
                        if hasattr(trace.marker, 'line'):
                            trace.marker.line.width = 2
                            trace.marker.line.color = 'white'
    return fig


def build_fallback_recommendations(summary_stats, segment_summary, mt, wt, cat_trend, new_customers_trend, quarterly_trend, weekday_pattern):
    rec = {}

    if not segment_summary.empty:
        top_segment = segment_summary.sort_values("avg_monetary", ascending=False).iloc[0]
        at_risk_segment = segment_summary[segment_summary["segment"] == "At Risk / Inactive Customers"]
        if at_risk_segment.empty:
            at_risk_segment = segment_summary.sort_values("avg_recency_days", ascending=False).head(1)
        at_risk_segment = at_risk_segment.iloc[0]
        top_discount_segment = segment_summary.sort_values("discount_usage_rate", ascending=False).iloc[0]
        top_aov_segment = segment_summary.sort_values("avg_order_value", ascending=False).iloc[0]
        top_diversity_segment = segment_summary.sort_values("category_diversity", ascending=False).iloc[0]
        top_return_segment = segment_summary.sort_values("return_rate", ascending=False).iloc[0]
        top_freq_segment = segment_summary.sort_values("avg_frequency", ascending=False).iloc[0]
    else:
        top_segment = None
        at_risk_segment = None
        top_discount_segment = None
        top_aov_segment = None
        top_diversity_segment = None
        top_return_segment = None
        top_freq_segment = None

    overall = summary_stats.get("overall_kpis", {})
    total_revenue = overall.get("total_revenue", 0)
    total_orders = overall.get("total_orders", 0)
    avg_order_value = overall.get("avg_order_value", 0)
    return_rate = overall.get("return_rate", 0)

    if not mt.empty:
        peak_month = mt.loc[mt["revenue"].idxmax(), "year_month"]
        peak_month_revenue = mt.loc[mt["revenue"].idxmax(), "revenue"]
        latest_month = mt.iloc[-1]
        rec["revenue_trend"] = f"Revenue is strongest in {peak_month} with ₹{peak_month_revenue:,.0f} and should stay at the center of campaign planning."
        rec["order_volume_trend"] = f"Order volume is tracking the same pattern as revenue, so inventory and fulfillment planning should stay aligned with the latest month {latest_month['year_month']}."
    else:
        rec["revenue_trend"] = "Revenue is being monitored closely and should guide campaign pacing across the filtered period."
        rec["order_volume_trend"] = "Order volume should be reviewed weekly so marketing and stock levels remain synchronized."

    if not wt.empty:
        best_weekday = wt.idxmax()
        rec["weekday_revenue"] = f"{best_weekday} generates the highest revenue in the filtered view, making it the best day for promotional pushes."
    else:
        rec["weekday_revenue"] = "Weekday revenue patterns should be used to time promotions around the highest-converting days."

    if not cat_trend.empty:
        top_category = cat_trend.groupby("category")["revenue"].sum().sort_values(ascending=False).idxmax()
        rec["category_trend"] = f"{top_category} is the most important category by revenue and should receive priority for merchandising and stock availability."
    else:
        rec["category_trend"] = "Category mix should be monitored for shifts in demand so inventory stays aligned with shopper behavior."

    if not new_customers_trend.empty:
        first_value = new_customers_trend.iloc[0]["new_customers"] if len(new_customers_trend) > 0 else 0
        last_value = new_customers_trend.iloc[-1]["new_customers"] if len(new_customers_trend) > 0 else 0
        if last_value >= first_value:
            rec["new_customer_growth"] = f"New customer acquisition is trending upward, increasing from {first_value} to {last_value} per month in the current view."
        else:
            rec["new_customer_growth"] = f"New customer acquisition is softening, falling from {first_value} to {last_value} per month in the current view."
    else:
        rec["new_customer_growth"] = "Customer acquisition should be reviewed against the latest campaign spend and conversion rate."

    if not quarterly_trend.empty:
        top_q = quarterly_trend.loc[quarterly_trend["revenue"].idxmax(), "label"]
        rec["quarterly_trend"] = f"The strongest quarter is {top_q}, suggesting that seasonal demand should shape launch and promotion planning."
    else:
        rec["quarterly_trend"] = "Quarterly seasonality should be used to plan the next marketing calendar around historical demand peaks."

    if top_segment is not None:
        rec["largest_segment"] = f"{top_segment['segment']} is the largest revenue contributor, with {top_segment['pct_of_revenue']:.1f}% of revenue from {top_segment['pct_of_customers']:.1f}% of customers."
    else:
        rec["largest_segment"] = "The largest customer segment should be protected with tailored retention and upsell offers."

    if top_segment is not None:
        rec["highest_spend_profile"] = f"{top_segment['segment']} should receive priority VIP treatment because it combines the strongest spend behavior with the highest monetary value."
    else:
        rec["highest_spend_profile"] = "High-spending customers should be prioritized for premium offers and service touches."

    if not segment_summary.empty:
        rec["segment_profile_summary"] = f"Segment behavior is concentrated around {top_segment['segment']} and {at_risk_segment['segment']}, so budget allocation should favor retention for the high-value group."
    else:
        rec["segment_profile_summary"] = "Segment mix should guide marketing investment across retention, acquisition, and reactivation."

    if top_freq_segment is not None:
        rec["recency_distribution"] = f"{top_freq_segment['segment']} has the strongest repeat purchase rhythm and should be re-engaged before recency begins to erode."
    else:
        rec["recency_distribution"] = "Recent purchase activity should be used to trigger timely retention nudges for inactive customers."

    if top_freq_segment is not None:
        rec["frequency_distribution"] = f"{top_freq_segment['segment']} has the strongest purchase frequency, making it a good candidate for loyalty and replenishment offers."
    else:
        rec["frequency_distribution"] = "Purchasing cadence should be used to identify who is ready for the next best offer."

    if top_segment is not None:
        rec["monetary_distribution"] = f"{top_segment['segment']} leads in monetary value and should receive the most attention for premium service and upsell planning."
    else:
        rec["monetary_distribution"] = "The highest-value shoppers should receive privileged treatment and a more personal service experience."

    rec["clustering_elbow"] = "The current segment structure looks stable enough for regular monthly review rather than frequent model churn."

    if top_aov_segment is not None:
        rec["highest_aov_segment"] = f"{top_aov_segment['segment']} has the highest average order value and should be targeted with bundle and premium-product offers."
    else:
        rec["highest_aov_segment"] = "High-value baskets should be prioritized for product bundles and cross-sells."

    if top_discount_segment is not None:
        rec["highest_discount_usage"] = f"{top_discount_segment['segment']} uses discounts most often, so promotions should be calibrated to protect margin while staying attractive."
    else:
        rec["highest_discount_usage"] = "Discounts should be reserved for the most price-sensitive segments to protect overall margin."

    if top_return_segment is not None:
        rec["highest_return_rate"] = f"{top_return_segment['segment']} has the highest return rate, so shipping, product quality, and delivery expectations should be reviewed first."
    else:
        rec["highest_return_rate"] = "The most return-prone segment should be reviewed for product fit, packaging, and delivery experience."

    if top_diversity_segment is not None:
        rec["most_diverse_segment"] = f"{top_diversity_segment['segment']} shows the broadest category diversity and is well suited for cross-sell expansion."
    else:
        rec["most_diverse_segment"] = "Cross-sell opportunities are strongest where category diversity is already broad."

    if top_segment is not None:
        rec["preferred_category"] = f"{top_segment['segment']} strongly favors {top_segment['top_category'] if 'top_category' in top_segment.index else 'its leading category'}, which makes it a good target for catalog personalization."
    else:
        rec["preferred_category"] = "Preferred category behavior should guide personalized homepage and email recommendations."

    if not weekday_pattern.empty:
        peak_day = weekday_pattern.idxmax()
        rec["weekday_purchase_pattern"] = f"{peak_day} is the clearest purchase peak, making it the best day for push notifications and campaign timing."
    else:
        rec["weekday_purchase_pattern"] = "Purchase timing should guide when outbound campaigns are sent to maximize response."

    rec["radar_comparison"] = "The segment radar shows where retention focus should be concentrated to improve both revenue and customer health."
    if top_segment is not None:
        rec["revenue_contribution"] = f"{top_segment['segment']} should receive the most investment because it contributes a disproportionate share of revenue relative to its size."
    else:
        rec["revenue_contribution"] = "Revenue contribution should be used to balance investment between growth and retention."

    rec["conclusions"] = [
        f"Revenue of ₹{total_revenue:,.0f} across {total_orders:,} orders is a strong signal to protect the highest-value segments while scaling acquisition.",
        f"Average order value of ₹{avg_order_value:,.0f} supports targeted upsell and bundle strategies for the best buyers.",
        f"Return rate of {return_rate:.1%} should be monitored closely and used to improve product experience and fulfillment quality.",
        "The current segment mix is strong enough to support a retention-first plan with selective growth investment.",
        "Cross-sell and personalized recommendations should be prioritized around the most active category and segment patterns."
    ]
    return rec


def render_recommendation(message, kind="info"):
    icon = {"info": "💡", "success": "✅", "warning": "⚠️"}.get(kind, "💡")
    st.markdown(
        f"""
        <div class="recommendation-card {kind}">
            <div class="recommendation-icon">{icon}</div>
            <div>{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# SIDEBAR FILTERS (Amazon-style)
# ---------------------------------------------------------------------------
total_orders_count = orders["order_id"].nunique()

with st.sidebar:
    # Header
    st.markdown('<div class="sidebar-header"><h2>🔍 Filters</h2></div>',
                unsafe_allow_html=True)

    # --- Gemini API Key ---
    api_key = resolve_api_key(st.secrets, os.environ)
    if HAS_GENAI:
        if not api_key:
            st.warning("⚠️ Gemini API key not found. Built-in fallback suggestions will be used.")
        else:
            st.success("🤖 Gemini AI suggestions active!")



    # --- Clear All Filters ---
    if st.button("🗑️ Clear All Filters", use_container_width=True, type="secondary"):
        for k in [k for k in st.session_state if k.startswith("filter_")]:
            del st.session_state[k]
        st.rerun()

    # --- Date Range ---
    with st.expander("📅 Date Range", expanded=True):
        date_min = orders["order_date"].min().date()
        date_max = orders["order_date"].max().date()
        dc1, dc2 = st.columns(2)
        with dc1:
            start_date = st.date_input("From", value=date_min, min_value=date_min,
                                        max_value=date_max, key="filter_date_start")
        with dc2:
            end_date = st.date_input("To", value=date_max, min_value=date_min,
                                      max_value=date_max, key="filter_date_end")

    # --- Category ---
    all_categories = sorted(orders["category"].unique())
    with st.expander("🏷️ Category", expanded=False):
        sel_categories = st.multiselect(
            "Select categories", all_categories, default=all_categories,
            key="filter_categories")

    # --- Price Range ---
    price_min_val = int(orders["total_amount"].min())
    price_max_val = int(orders["total_amount"].max()) + 1
    with st.expander("💰 Price Range", expanded=False):
        price_range = st.slider(
            "Order amount (₹)", min_value=price_min_val, max_value=price_max_val,
            value=(price_min_val, price_max_val), format="₹%d",
            key="filter_price")

    # --- Payment Method ---
    all_payment_methods = sorted(orders["payment_method"].unique())
    with st.expander("💳 Payment Method", expanded=False):
        sel_payment = st.multiselect(
            "Select methods", all_payment_methods, default=all_payment_methods,
            key="filter_payment")

    # --- Order Status ---
    all_statuses = sorted(orders["order_status"].unique())
    default_statuses = [s for s in all_statuses if s != "Cancelled"]
    with st.expander("📦 Order Status", expanded=False):
        sel_status = st.multiselect(
            "Select statuses", all_statuses, default=default_statuses,
            key="filter_status")

    # --- Customer Segment ---
    all_segments = sorted(features["segment"].unique())
    with st.expander("👥 Customer Segment", expanded=False):
        sel_segments_filter = st.multiselect(
            "Select segments", all_segments, default=all_segments,
            key="filter_segments")

    # --- State ---
    all_states = sorted(orders["state"].dropna().unique())
    with st.expander("📍 State", expanded=False):
        sel_states = st.multiselect(
            "Select states", all_states, default=all_states,
            key="filter_states")

    # --- Gender ---
    all_genders = sorted(orders["gender"].dropna().unique())
    with st.expander("⚧ Gender", expanded=False):
        sel_genders = st.multiselect(
            "Select genders", all_genders, default=all_genders,
            key="filter_genders")

    # --- Active filter count ---
    st.markdown("---")
    active_filters = 0
    if start_date != date_min or end_date != date_max:
        active_filters += 1
    if len(sel_categories) != len(all_categories):
        active_filters += 1
    if price_range != (price_min_val, price_max_val):
        active_filters += 1
    if len(sel_payment) != len(all_payment_methods):
        active_filters += 1
    if set(sel_status) != set(default_statuses):
        active_filters += 1
    if len(sel_segments_filter) != len(all_segments):
        active_filters += 1
    if len(sel_states) != len(all_states):
        active_filters += 1
    if len(sel_genders) != len(all_genders):
        active_filters += 1

    if active_filters > 0:
        st.markdown(
            f'<div class="filter-count-badge">{active_filters} filter'
            f'{"s" if active_filters != 1 else ""} active</div>',
            unsafe_allow_html=True)
    else:
        st.caption("No filters active — showing all data.")

# ---------------------------------------------------------------------------
# APPLY FILTERS
# ---------------------------------------------------------------------------
orders_f = orders.copy()

# Date range
orders_f = orders_f[
    (orders_f["order_date"].dt.date >= start_date) &
    (orders_f["order_date"].dt.date <= end_date)
]

# Category
if sel_categories:
    orders_f = orders_f[orders_f["category"].isin(sel_categories)]
else:
    orders_f = orders_f.iloc[0:0]

# Price range
orders_f = orders_f[
    (orders_f["total_amount"] >= price_range[0]) &
    (orders_f["total_amount"] <= price_range[1])
]

# Payment method
if sel_payment:
    orders_f = orders_f[orders_f["payment_method"].isin(sel_payment)]
else:
    orders_f = orders_f.iloc[0:0]

# Order status
if sel_status:
    orders_f = orders_f[orders_f["order_status"].isin(sel_status)]
else:
    orders_f = orders_f.iloc[0:0]

# State
if sel_states:
    orders_f = orders_f[orders_f["state"].isin(sel_states)]

# Gender
if sel_genders:
    orders_f = orders_f[orders_f["gender"].isin(sel_genders)]

# Segment (via customer IDs from features table)
if sel_segments_filter:
    seg_cids = features[features["segment"].isin(sel_segments_filter)]["customer_id"].unique()
    orders_f = orders_f[orders_f["customer_id"].isin(seg_cids)]
else:
    orders_f = orders_f.iloc[0:0]

# Derive filtered features
filtered_cids = orders_f["customer_id"].unique()
features_f = features[features["customer_id"].isin(filtered_cids)].copy()
if sel_segments_filter:
    features_f = features_f[features_f["segment"].isin(sel_segments_filter)]

sel_segments = sorted(features_f["segment"].unique()) if len(features_f) > 0 else []

# Recompute segment_summary from filtered features
if len(features_f) > 0:
    segment_summary = features_f.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
        avg_order_value=("avg_order_value", "mean"),
        avg_basket_size=("avg_basket_size", "mean"),
        discount_usage_rate=("discount_usage_rate", "mean"),
        return_rate=("return_rate", "mean"),
        category_diversity=("category_diversity", "mean"),
    ).round(2).reset_index()
    segment_summary["pct_of_customers"] = (
        segment_summary["customers"] / segment_summary["customers"].sum() * 100
    ).round(1)
    _rev_total = (segment_summary["avg_monetary"] * segment_summary["customers"]).sum()
    segment_summary["pct_of_revenue"] = (
        segment_summary["avg_monetary"] * segment_summary["customers"] / _rev_total * 100
    ).round(1) if _rev_total > 0 else 0
    if "conversion_rate" in features_f.columns:
        _conv = features_f.groupby("segment")["conversion_rate"].mean().round(2)
        segment_summary = segment_summary.merge(_conv.reset_index(), on="segment", how="left")
    _pref_cat = features_f.groupby("segment")["favorite_category"].agg(
        lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "N/A")
    segment_summary["top_category"] = segment_summary["segment"].map(_pref_cat)

# Recompute new_customers_trend from filtered orders
if len(orders_f) > 0:
    _fpm = orders_f.groupby("customer_id")["order_date"].min().dt.to_period("M").astype(str)
    new_customers_trend = _fpm.value_counts().sort_index().reset_index()
    new_customers_trend.columns = ["year_month", "new_customers"]

# Recompute quarterly_trend from filtered orders
if len(orders_f) > 0:
    _qt = orders_f.copy()
    _qt["year"] = _qt["order_date"].dt.year
    _qt["quarter"] = _qt["order_date"].dt.quarter
    quarterly_trend = _qt.groupby(["year", "quarter"]).agg(
        revenue=("total_amount", "sum"), orders=("order_id", "nunique")
    ).reset_index()
    quarterly_trend["label"] = (
        "Q" + quarterly_trend["quarter"].astype(str) + " " + quarterly_trend["year"].astype(str)
    )

# Recompute trends and patterns for prompt and tabs
if len(orders_f) > 0:
    # Monthly trend
    mt = orders_f.groupby(orders_f["order_date"].dt.to_period("M").astype(str)).agg(
        revenue=("total_amount", "sum"), orders=("order_id", "nunique"),
        customers=("customer_id", "nunique")
    ).reset_index().rename(columns={"order_date": "year_month"})
    mt.columns = ["year_month", "revenue", "orders", "customers"]
    mt = mt.sort_values("year_month")

    # Weekday trend
    wt = orders_f.groupby(orders_f["order_date"].dt.day_name())["total_amount"].sum()
    wt = wt.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])

    # Category monthly trend
    cat_trend = orders_f.groupby([orders_f["order_date"].dt.to_period("M").astype(str), "category"])["total_amount"] \
        .sum().reset_index()
    cat_trend.columns = ["year_month", "category", "revenue"]
else:
    mt = pd.DataFrame(columns=["year_month", "revenue", "orders", "customers"])
    wt = pd.Series(dtype=float)
    cat_trend = pd.DataFrame(columns=["year_month", "category", "revenue"])

if len(features_f) > 0:
    # Preferred category per segment
    pref = features_f.groupby(["segment", "favorite_category"]).size().reset_index(name="customers")
    
    # Time of purchase pattern (weekday)
    seg_customer_ids = features_f["customer_id"].unique()
    seg_orders = orders_f[orders_f["customer_id"].isin(seg_customer_ids)]
    weekday_pattern = seg_orders["order_date"].dt.day_name().value_counts().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
else:
    pref = pd.DataFrame(columns=["segment", "favorite_category", "customers"])
    weekday_pattern = pd.Series(dtype=int)

# Prepare compact summary dict
summary_stats = {
    "overall_kpis": {
        "total_revenue": float(orders_f['total_amount'].sum()),
        "total_orders": int(orders_f['order_id'].nunique()),
        "active_customers": int(orders_f['customer_id'].nunique()),
        "avg_order_value": float(orders_f['total_amount'].mean()),
        "return_rate": float(orders_f['is_returned'].mean()),
    },
    "monthly_revenue_trend": mt[["year_month", "revenue", "orders"]].to_dict(orient="records") if not mt.empty else [],
    "weekday_revenue_distribution": wt.to_dict() if not wt.empty else {},
    "revenue_by_product_category": cat_trend.groupby("category")["revenue"].sum().to_dict() if not cat_trend.empty else {},
    "new_customer_acquisition_trend": new_customers_trend.to_dict(orient="records") if not new_customers_trend.empty else [],
    "quarterly_revenue_trend": quarterly_trend[["label", "revenue"]].to_dict(orient="records") if not quarterly_trend.empty else [],
    "customer_segments_summary": segment_summary.to_dict(orient="records") if not segment_summary.empty else [],
}

# Fetch AI recommendations if key is set, otherwise use built-in fallback suggestions.
ai_recommendations = None
if api_key:
    with st.spinner("🧠 Generating AI suggestions via Gemini 2.5..."):
        ai_recommendations = get_ai_recommendations(json.dumps(summary_stats, default=str), api_key)

if not ai_recommendations:
    ai_recommendations = build_fallback_recommendations(
        summary_stats,
        segment_summary,
        mt,
        wt,
        cat_trend,
        new_customers_trend,
        quarterly_trend,
        weekday_pattern,
    )

# ---------------------------------------------------------------------------
# HEADER + KPIs
# ---------------------------------------------------------------------------

def add_recommendation(key):
    if ai_recommendations and key in ai_recommendations and ai_recommendations[key]:
        render_recommendation(ai_recommendations[key], kind="info")



st.title("E-Commerce Analytics Dashboard")
st.caption("Trend Analysis · Customer Segmentation · Behavioral Analysis")

# Filter summary bar
if active_filters > 0:
    _filtered_count = orders_f["order_id"].nunique() if len(orders_f) > 0 else 0
    st.markdown(
        f'<div class="filter-summary-bar">🔍 Showing <b>{_filtered_count:,}</b> of '
        f'<b>{total_orders_count:,}</b> orders &nbsp;·&nbsp; '
        f'{active_filters} filter{"s" if active_filters != 1 else ""} active</div>',
        unsafe_allow_html=True)

# Empty state check
if len(orders_f) == 0:
    st.warning("⚠️ No orders match your current filter selection. "
               "Adjust the filters in the sidebar to see data.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Revenue", f"₹{orders_f['total_amount'].sum():,.0f}")
k2.metric("Total Orders", f"{orders_f['order_id'].nunique():,}")
k3.metric("Active Customers", f"{orders_f['customer_id'].nunique():,}")
k4.metric("Avg Order Value", f"₹{orders_f['total_amount'].mean():,.0f}")
k5.metric("Return Rate", f"{orders_f['is_returned'].mean():.1%}")

st.markdown("---")

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [" Trend Analysis", "Customer Segmentation", " Behavioral Analysis", " Conclusion"]
)

# =========================== TAB 1: TREND ANALYSIS =========================


with tab1:
    st.subheader("Monthly Revenue & Order Trend")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mt["year_month"], y=mt["revenue"], name="Revenue",
                              mode="lines+markers", line=dict(color="#10b981", width=3)))
    fig.update_layout(height=400, xaxis_title="Month", yaxis_title="Revenue (₹)",
                       hovermode="x unified", margin=dict(t=20))
    st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
    add_recommendation("revenue_trend")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Orders per Month")
        fig2 = px.bar(mt, x="year_month", y="orders", color_discrete_sequence=["#3b82f6"])
        fig2.update_layout(height=350, margin=dict(t=20))
        st.plotly_chart(apply_custom_theme(fig2), use_container_width=True, theme=None)
        add_recommendation("order_volume_trend")
    with c2:
        st.subheader("Revenue by Day of Week")
        fig3 = px.bar(x=wt.index, y=wt.values, color_discrete_sequence=["#f59e0b"])
        fig3.update_layout(height=350, xaxis_title="", yaxis_title="Revenue (₹)", margin=dict(t=20))
        st.plotly_chart(apply_custom_theme(fig3), use_container_width=True, theme=None)
        add_recommendation("weekday_revenue")

    st.subheader("Category / Product Trend Over Time")
    fig4 = px.area(cat_trend, x="year_month", y="revenue", color="category")
    fig4.update_layout(height=420, margin=dict(t=20))
    st.plotly_chart(apply_custom_theme(fig4), use_container_width=True, theme=None)
    add_recommendation("category_trend")

    st.subheader("Customer Growth Trend (New Customers per Month)")
    fig5 = px.line(new_customers_trend, x="year_month", y="new_customers", markers=True,
                    color_discrete_sequence=["#8b5cf6"])
    fig5.update_layout(height=350, margin=dict(t=20))
    st.plotly_chart(apply_custom_theme(fig5), use_container_width=True, theme=None)
    add_recommendation("new_customer_growth")

    st.subheader("Seasonal / Festival Impact (Quarterly)")
    fig6 = px.bar(quarterly_trend, x="label", y="revenue", color="revenue",
                   color_continuous_scale=["#d1fae5", "#10b981", "#047857"])
    fig6.update_layout(height=350, xaxis_title="Quarter", margin=dict(t=20))
    st.plotly_chart(apply_custom_theme(fig6), use_container_width=True, theme=None)
    add_recommendation("quarterly_trend")

# ======================= TAB 2: CUSTOMER SEGMENTATION =======================
with tab2:
    st.subheader("Customer Segments (K-Means Clustering on RFM + Behavioral Features)")

    c1, c2 = st.columns([1, 1.3])
    with c1:
        seg_counts = features_f["segment"].value_counts().reset_index()
        seg_counts.columns = ["segment", "customers"]
        fig = px.pie(seg_counts, names="segment", values="customers", hole=0.45,
                     color="segment", color_discrete_map=SEGMENT_COLORS)
        fig.update_layout(height=420, margin=dict(t=20))
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("largest_segment")
    with c2:
        fig = px.scatter(features_f, x="recency_days", y="monetary", size="frequency",
                          color="segment", color_discrete_map=SEGMENT_COLORS,
                          hover_data=["customer_name", "frequency", "avg_order_value"],
                          labels={"recency_days": "Recency (days since last order)",
                                  "monetary": "Total Spend (₹)"})
        fig.update_layout(height=420, margin=dict(t=20))
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("highest_spend_profile")

    st.subheader("Segment Profile Summary")
    display_cols = ["segment", "customers", "pct_of_customers", "pct_of_revenue",
                     "avg_recency_days", "avg_frequency", "avg_monetary", "avg_order_value", "top_category"]
    st.dataframe(
        segment_summary[segment_summary["segment"].isin(sel_segments)][display_cols]
        .sort_values("avg_monetary", ascending=False)
        .rename(columns={
            "pct_of_customers": "% of Customers", "pct_of_revenue": "% of Revenue",
            "avg_recency_days": "Avg Recency (days)", "avg_frequency": "Avg Orders",
            "avg_monetary": "Avg Lifetime Spend (₹)", "avg_order_value": "Avg Order Value (₹)",
            "top_category": "Top Category"
        }),
        width='stretch', hide_index=True
    )
    add_recommendation("segment_profile_summary")

    st.subheader("RFM Distribution by Segment")
    c1, c2, c3 = st.columns(3)
    with c1:
        fig = px.box(features_f, x="segment", y="recency_days", color="segment",
                      color_discrete_map=SEGMENT_COLORS)
        fig.update_layout(height=350, showlegend=False, xaxis_title="", margin=dict(t=20))
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("recency_distribution")
    with c2:
        fig = px.box(features_f, x="segment", y="frequency", color="segment",
                      color_discrete_map=SEGMENT_COLORS)
        fig.update_layout(height=350, showlegend=False, xaxis_title="", margin=dict(t=20))
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("frequency_distribution")
    with c3:
        fig = px.box(features_f, x="segment", y="monetary", color="segment",
                      color_discrete_map=SEGMENT_COLORS)
        fig.update_layout(height=350, showlegend=False, xaxis_title="", margin=dict(t=20))
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("monetary_distribution")

    with st.expander("How segments were determined (Elbow Method / Silhouette Score)"):
        elbow = summary["elbow_data"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["inertia"], name="Inertia (Elbow)",
                                  yaxis="y1", mode="lines+markers"))
        fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["silhouette"], name="Silhouette Score",
                                  yaxis="y2", mode="lines+markers"))
        fig.update_layout(
            height=350,
            yaxis=dict(title="Inertia"),
            yaxis2=dict(title="Silhouette Score", overlaying="y", side="right"),
            xaxis=dict(title="Number of Clusters (k)"),
            legend=dict(orientation="h", y=1.1)
        )
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("clustering_elbow")
        st.caption("Final model uses k=5 clusters, mapped to business-friendly segment names "
                   "based on each cluster's average recency, frequency, and monetary value.")

    st.subheader("Explore Individual Customers")
    st.dataframe(
        features_f[["customer_id", "customer_name", "segment", "recency_days", "frequency",
                    "monetary", "avg_order_value", "favorite_category", "city"]]
        .sort_values("monetary", ascending=False).head(200),
        width='stretch', hide_index=True
    )


# ======================= TAB 3: BEHAVIORAL ANALYSIS =========================
with tab3:
    st.subheader("Purchase Behavior by Segment")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(segment_summary[segment_summary["segment"].isin(sel_segments)],
                      x="segment", y="avg_order_value", color="segment",
                      color_discrete_map=SEGMENT_COLORS, title="Avg Order Value by Segment")
        fig.update_layout(height=380, showlegend=False, xaxis_title="", margin=dict(t=40))
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("highest_aov_segment")
    with c2:
        fig = px.bar(segment_summary[segment_summary["segment"].isin(sel_segments)],
                      x="segment", y="discount_usage_rate", color="segment",
                      color_discrete_map=SEGMENT_COLORS, title="Discount Usage Rate by Segment")
        fig.update_layout(height=380, showlegend=False, xaxis_title="", yaxis_tickformat=".0%",
                           margin=dict(t=40))
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("highest_discount_usage")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(segment_summary[segment_summary["segment"].isin(sel_segments)],
                      x="segment", y="return_rate", color="segment",
                      color_discrete_map=SEGMENT_COLORS, title="Return Rate by Segment")
        fig.update_layout(height=380, showlegend=False, xaxis_title="", yaxis_tickformat=".0%",
                           margin=dict(t=40))
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("highest_return_rate")
    with c2:
        fig = px.bar(segment_summary[segment_summary["segment"].isin(sel_segments)],
                      x="segment", y="category_diversity", color="segment",
                      color_discrete_map=SEGMENT_COLORS, title="Category Diversity by Segment")
        fig.update_layout(height=380, showlegend=False, xaxis_title="", margin=dict(t=40))
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
        add_recommendation("most_diverse_segment")

    st.subheader("Preferred Category by Segment")
    fig = px.bar(pref, x="segment", y="customers", color="favorite_category", barmode="stack")
    fig.update_layout(height=420, xaxis_title="", margin=dict(t=20))
    fig.update_xaxes(tickangle=30)
    st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
    add_recommendation("preferred_category")

    st.subheader("Time of Purchase Pattern (Weekday) — Filtered Customers")
    fig = px.line_polar(r=weekday_pattern.values if not weekday_pattern.empty else [0]*7, theta=weekday_pattern.index if not weekday_pattern.empty else ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], line_close=True)
    fig.update_traces(fill="toself")
    fig.update_layout(height=420, margin=dict(t=20))
    st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
    add_recommendation("weekday_purchase_pattern")

# ========================= TAB 4: CONCLUSION ==========================
with tab4:
    st.subheader("Conclusion & Recommended Actions")
    if ai_recommendations and "conclusions" in ai_recommendations and ai_recommendations["conclusions"]:
        for i, insight in enumerate(ai_recommendations["conclusions"], 1):
            render_recommendation(f"{i}. {insight}", kind="success")
    else:
        render_recommendation("No AI conclusions available. The built-in insight set will be shown instead.", kind="warning")

    st.subheader("Segment Comparison Radar")
    radar_metrics = ["avg_recency_days", "avg_frequency", "avg_monetary", "avg_order_value", "category_diversity"]
    radar_df = segment_summary[segment_summary["segment"].isin(sel_segments)].copy()
    if not radar_df.empty:
        norm = radar_df[radar_metrics].apply(lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9))
        fig = go.Figure()
        for i, row in radar_df.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=norm.loc[i].values.tolist() + [norm.loc[i].values[0]],
                theta=radar_metrics + [radar_metrics[0]],
                fill="toself", name=row["segment"],
                line=dict(color=SEGMENT_COLORS.get(row["segment"]))
            ))
        fig.update_layout(height=500, polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
    add_recommendation("radar_comparison")

    st.subheader("Revenue Contribution: Segment vs Customer Share")
    if not segment_summary.empty:
        fig = px.scatter(segment_summary[segment_summary["segment"].isin(sel_segments)],
                          x="pct_of_customers", y="pct_of_revenue", size="avg_monetary",
                          color="segment", color_discrete_map=SEGMENT_COLORS, text="segment")
        fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dot", color="gray"))
        fig.update_traces(textposition="top center")
        fig.update_layout(height=450, xaxis_title="% of Customers", yaxis_title="% of Revenue", margin=dict(t=20))
        st.plotly_chart(apply_custom_theme(fig), use_container_width=True, theme=None)
    add_recommendation("revenue_contribution")
    st.caption("Segments above the diagonal line generate more revenue share than their customer share — "
               "the classic 80/20 pattern to prioritize in retention strategy.")

st.markdown("---")
st.caption("E-Commerce Analytics Flow — Data Collection → Cleaning → Feature Engineering → EDA → "
           "Segmentation → Behavioral Analysis → Trend Analysis → Conclusion → Dashboard")





