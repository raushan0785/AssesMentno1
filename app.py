# app.py
import streamlit as st
import pandas as pd
import numpy as np
from src.preprocess import (
    load_and_merge, aggregate_daily, campaign_table, funnel_agg,
    channel_performance, state_performance, tactic_performance, weekly_trends
)
from src.metrics import (
    safe_divide, calculate_cac, calculate_ltv, calculate_ltv_cac_ratio,
    calculate_roas, calculate_ctr, calculate_cpc, calculate_cpm,
    calculate_conversion_rate, calculate_profit_margin, calculate_revenue_per_order,
    calculate_attribution_rate, calculate_efficiency_score, calculate_performance_grade
)
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    layout="wide", 
    page_title="Marketing Intelligence Dashboard",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .insight-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff6b6b;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">📊 Marketing Intelligence Dashboard</h1>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; margin-bottom: 2rem;">
    <p style="font-size: 1.2rem; color: #666;">
        Comprehensive analysis of marketing performance across Facebook, Google, and TikTok channels
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar - Data Load
st.sidebar.header("📁 Data Sources")
use_sample = st.sidebar.checkbox("Load sample CSVs from ./data/", value=True)
uploaded = {}
if not use_sample:
    st.sidebar.info("Upload your CSV files:")
    uploaded['facebook'] = st.sidebar.file_uploader("Facebook.csv", type=["csv"])
    uploaded['google'] = st.sidebar.file_uploader("Google.csv", type=["csv"])
    uploaded['tiktok'] = st.sidebar.file_uploader("TikTok.csv", type=["csv"])
    uploaded['business'] = st.sidebar.file_uploader("Business.csv", type=["csv"])

# Load Data
try:
    if use_sample:
        fb_path = "data/Facebook.csv"
        gg_path = "data/Google.csv"
        tt_path = "data/TikTok.csv"
        biz_path = "data/Business.csv"
        mkt, biz = load_and_merge(fb_path, gg_path, tt_path, biz_path, from_upload=False)
    else:
        if not all(uploaded.values()):
            st.warning("Please upload all 4 CSVs or toggle 'Load sample CSVs'.")
            st.stop()
        mkt, biz = load_and_merge(
            uploaded['facebook'], uploaded['google'], uploaded['tiktok'], uploaded['business'], 
            from_upload=True
        )
except FileNotFoundError as e:
    st.error(f"Could not find files: {e}")
    st.stop()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Validate dates
if mkt["date"].isna().all() or biz["date"].isna().all():
    st.error("No valid dates found in your CSVs. Make sure they are in dd-mm-yyyy format!")
    st.stop()

# Aggregate daily
daily = aggregate_daily(mkt, biz)

# Sidebar - Filters
st.sidebar.header("🔍 Filters")
min_date = daily["date"].min()
max_date = daily["date"].max()
date_range = st.sidebar.date_input(
    "Date range", 
    value=[min_date, max_date], 
    min_value=min_date, 
    max_value=max_date
)

channels = st.sidebar.multiselect(
    "Channels",
    options=sorted(mkt["channel"].dropna().unique()),
    default=sorted(mkt["channel"].dropna().unique())
)

states = None
if "state" in mkt.columns:
    states = st.sidebar.multiselect(
        "States", 
        options=sorted(mkt["state"].dropna().unique()), 
        default=sorted(mkt["state"].dropna().unique())
    )

tactics = None
if "tactic" in mkt.columns:
    tactics = st.sidebar.multiselect(
        "Tactics", 
        options=sorted(mkt["tactic"].dropna().unique()), 
        default=sorted(mkt["tactic"].dropna().unique())
    )

# Filter data
start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
mask = (daily["date"] >= start) & (daily["date"] <= end)

# Apply channel filter if channels are selected
if channels and len(channels) > 0:
    # For daily aggregated data, we need to check if any of the selected channels are in the channel string
    channel_mask = daily["channel"].str.contains("|".join(channels), case=False, na=False)
    mask = mask & channel_mask

# Apply state filter if states are selected
if states and len(states) > 0:
    state_mask = daily["state"].str.contains("|".join(states), case=False, na=False)
    mask = mask & state_mask

# Apply tactic filter if tactics are selected
if tactics and len(tactics) > 0:
    tactic_mask = daily["tactic"].str.contains("|".join(tactics), case=False, na=False)
    mask = mask & tactic_mask

filtered = daily[mask].copy()
if filtered.empty:
    st.warning("No data for selected filters. Try a broader date range or remove filters.")
    st.info(f"Available date range: {daily['date'].min().strftime('%Y-%m-%d')} to {daily['date'].max().strftime('%Y-%m-%d')}")
    st.info(f"Available channels: {', '.join(sorted(daily['channel'].dropna().unique()))}")
    if 'state' in daily.columns:
        st.info(f"Available states: {', '.join(sorted(daily['state'].dropna().unique()))}")
    if 'tactic' in daily.columns:
        st.info(f"Available tactics: {', '.join(sorted(daily['tactic'].dropna().unique()))}")
    st.stop()

# Calculate key metrics
total_spend = filtered["spend"].sum()
total_attr_rev = filtered.get("attributed_revenue", pd.Series([0])).sum()
total_revenue = filtered.get("total_revenue", pd.Series([np.nan])).sum()
orders = filtered.get("orders", pd.Series([np.nan])).sum()
new_customers = filtered.get("new_customers", pd.Series([np.nan])).sum()
gross_profit = filtered.get("gross_profit", pd.Series([np.nan])).sum()

# Advanced metrics
roas = calculate_roas(total_attr_rev, total_spend)
cac = calculate_cac(total_spend, new_customers)
ltv = calculate_ltv(total_revenue, new_customers)
ltv_cac_ratio = calculate_ltv_cac_ratio(ltv, cac)
attribution_rate = calculate_attribution_rate(total_attr_rev, total_revenue)
profit_margin = calculate_profit_margin(gross_profit, total_revenue)

# Key Performance Indicators
st.header("📈 Key Performance Indicators")
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.metric(
        "Total Spend", 
        f"${total_spend:,.0f}",
        help="Total marketing spend across all channels"
    )

with k2:
    st.metric(
        "Attributed Revenue", 
        f"${total_attr_rev:,.0f}",
        help="Revenue directly attributed to marketing campaigns"
    )

with k3:
    st.metric(
        "ROAS", 
        f"{roas:.2f}",
        help="Return on Ad Spend - Revenue per dollar spent"
    )

with k4:
    st.metric(
        "CAC", 
        f"${cac:.0f}" if not np.isnan(cac) else "N/A",
        help="Customer Acquisition Cost"
    )

with k5:
    st.metric(
        "LTV:CAC Ratio", 
        f"{ltv_cac_ratio:.1f}" if not np.isnan(ltv_cac_ratio) else "N/A",
        help="Lifetime Value to Customer Acquisition Cost ratio"
    )

# Additional KPIs
k6, k7, k8, k9, k10 = st.columns(5)

with k6:
    st.metric(
        "Total Revenue", 
        f"${total_revenue:,.0f}" if not np.isnan(total_revenue) else "N/A",
        help="Total business revenue"
    )

with k7:
    st.metric(
        "Orders", 
        f"{int(orders):,}" if not np.isnan(orders) else "N/A",
        help="Total number of orders"
    )

with k8:
    st.metric(
        "New Customers", 
        f"{int(new_customers):,}" if not np.isnan(new_customers) else "N/A",
        help="Number of new customers acquired"
    )

with k9:
    st.metric(
        "Attribution Rate", 
        f"{attribution_rate:.1f}%" if not np.isnan(attribution_rate) else "N/A",
        help="Percentage of revenue attributed to marketing"
    )

with k10:
    st.metric(
        "Profit Margin", 
        f"{profit_margin:.1f}%" if not np.isnan(profit_margin) else "N/A",
        help="Gross profit margin"
    )

# Performance Insights
st.header("💡 Performance Insights")

# Calculate performance grades for each channel
channel_perf = channel_performance(filtered)
insights = []

for _, row in channel_perf.iterrows():
    grade = calculate_performance_grade(row['roas'], row['ctr'], row['conversion_rate'])
    insights.append(f"**{row['channel'].title()}**: Grade {grade} (ROAS: {row['roas']:.2f}, CTR: {row['ctr']:.2f}%, Conv: {row['conversion_rate']:.2f}%)")

if insights:
    st.markdown("### Channel Performance Grades")
    for insight in insights:
        st.markdown(f"• {insight}")

# Best and worst performing channels
if len(channel_perf) > 0:
    best_channel = channel_perf.iloc[0]
    worst_channel = channel_perf.iloc[-1]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="success-box">
            <h4>🏆 Best Performing Channel</h4>
            <p><strong>{best_channel['channel'].title()}</strong></p>
            <p>ROAS: {best_channel['roas']:.2f} | CTR: {best_channel['ctr']:.2f}% | Spend: ${best_channel['spend']:,.0f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Needs Attention</h4>
            <p><strong>{worst_channel['channel'].title()}</strong></p>
            <p>ROAS: {worst_channel['roas']:.2f} | CTR: {worst_channel['ctr']:.2f}% | Spend: ${worst_channel['spend']:,.0f}</p>
        </div>
        """, unsafe_allow_html=True)

# Time Series Analysis
st.header("📅 Time Series Analysis")

# Create subplot for multiple metrics
fig_trends = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Spend vs Revenue', 'Orders & New Customers', 'ROAS Trend', 'Conversion Metrics'),
    specs=[[{"secondary_y": True}, {"secondary_y": True}],
               [{"secondary_y": True}, {"secondary_y": True}]]
)

# Daily aggregated data for trends
daily_trends = filtered.groupby("date").agg({
    "spend": "sum",
    "attributed_revenue": "sum",
    "total_revenue": "sum",
    "orders": "sum",
    "new_customers": "sum",
    "impressions": "sum",
    "clicks": "sum"
}).reset_index()

# Calculate daily metrics
daily_trends["roas"] = daily_trends["attributed_revenue"] / daily_trends["spend"].replace(0, np.nan)
daily_trends["ctr"] = daily_trends["clicks"] / daily_trends["impressions"].replace(0, np.nan) * 100
daily_trends["conversion_rate"] = daily_trends["orders"] / daily_trends["clicks"].replace(0, np.nan) * 100

# Plot 1: Spend vs Revenue
fig_trends.add_trace(
    go.Scatter(x=daily_trends["date"], y=daily_trends["spend"], name="Spend", line=dict(color="red")),
    row=1, col=1, secondary_y=False
)
fig_trends.add_trace(
    go.Scatter(x=daily_trends["date"], y=daily_trends["attributed_revenue"], name="Attributed Revenue", line=dict(color="green")),
    row=1, col=1, secondary_y=True
)

# Plot 2: Orders & New Customers
fig_trends.add_trace(
    go.Scatter(x=daily_trends["date"], y=daily_trends["orders"], name="Orders", line=dict(color="blue")),
    row=1, col=2, secondary_y=False
)
fig_trends.add_trace(
    go.Scatter(x=daily_trends["date"], y=daily_trends["new_customers"], name="New Customers", line=dict(color="orange")),
    row=1, col=2, secondary_y=True
)

# Plot 3: ROAS Trend
fig_trends.add_trace(
    go.Scatter(x=daily_trends["date"], y=daily_trends["roas"], name="ROAS", line=dict(color="purple")),
    row=2, col=1, secondary_y=False
)

# Plot 4: Conversion Metrics
fig_trends.add_trace(
    go.Scatter(x=daily_trends["date"], y=daily_trends["ctr"], name="CTR %", line=dict(color="brown")),
    row=2, col=2, secondary_y=False
)
fig_trends.add_trace(
    go.Scatter(x=daily_trends["date"], y=daily_trends["conversion_rate"], name="Conversion Rate %", line=dict(color="pink")),
    row=2, col=2, secondary_y=True
)

# Update layout
fig_trends.update_layout(
    height=600,
    title_text="Marketing Performance Trends",
    showlegend=True
)

st.plotly_chart(fig_trends, use_container_width=True)

# Channel Performance Analysis
st.header("📊 Channel Performance Analysis")

channel_data = channel_performance(filtered)

# Channel comparison charts
col1, col2 = st.columns(2)

with col1:
    # Spend vs Revenue by Channel
    fig_spend_rev = px.bar(
        channel_data, 
        x="channel", 
        y=["spend", "attributed_revenue"], 
        barmode="group",
        title="Spend vs Attributed Revenue by Channel",
        color_discrete_map={"spend": "#ff6b6b", "attributed_revenue": "#4ecdc4"}
    )
    fig_spend_rev.update_layout(height=400)
    st.plotly_chart(fig_spend_rev, use_container_width=True)

with col2:
    # ROAS by Channel
    fig_roas = px.bar(
        channel_data.sort_values("roas", ascending=False), 
        x="channel", 
        y="roas",
        title="ROAS by Channel",
        color="roas",
        color_continuous_scale="RdYlGn"
    )
    fig_roas.update_layout(height=400)
    st.plotly_chart(fig_roas, use_container_width=True)

# Channel efficiency metrics
col3, col4 = st.columns(2)

with col3:
    # CTR and Conversion Rate
    fig_efficiency = px.scatter(
        channel_data,
        x="ctr",
        y="conversion_rate",
        size="spend",
        color="roas",
        hover_name="channel",
        title="Channel Efficiency: CTR vs Conversion Rate",
        color_continuous_scale="RdYlGn"
    )
    fig_efficiency.update_layout(height=400)
    st.plotly_chart(fig_efficiency, use_container_width=True)

with col4:
    # CAC vs LTV
    fig_cac_ltv = px.scatter(
        channel_data,
        x="cac",
        y="ltv",
        size="spend",
        color="ltv_cac_ratio",
        hover_name="channel",
        title="Customer Economics: CAC vs LTV",
        color_continuous_scale="RdYlGn"
    )
    fig_cac_ltv.update_layout(height=400)
    st.plotly_chart(fig_cac_ltv, use_container_width=True)

# Geographic Analysis
if "state" in mkt.columns and len(states) > 1:
    st.header("🗺️ Geographic Performance")
    
    state_data = state_performance(filtered)
    
    if not state_data.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            # State performance by spend
            fig_state_spend = px.bar(
                state_data.head(10),
                x="state",
                y="spend",
                title="Top 10 States by Marketing Spend",
                color="spend",
                color_continuous_scale="Blues"
            )
            fig_state_spend.update_layout(height=400)
            st.plotly_chart(fig_state_spend, use_container_width=True)
        
        with col2:
            # State ROAS
            fig_state_roas = px.bar(
                state_data.head(10),
                x="state",
                y="roas",
                title="ROAS by State (Top 10)",
                color="roas",
                color_continuous_scale="RdYlGn"
            )
            fig_state_roas.update_layout(height=400)
            st.plotly_chart(fig_state_roas, use_container_width=True)

# Tactical Analysis
if "tactic" in mkt.columns:
    st.header("🎯 Tactical Performance")
    
    tactic_data = tactic_performance(filtered)
    
    if not tactic_data.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            # Tactic performance
            fig_tactic = px.bar(
                tactic_data,
                x="tactic",
                y=["spend", "attributed_revenue"],
                barmode="group",
                title="Spend vs Revenue by Tactic",
                color_discrete_map={"spend": "#ff6b6b", "attributed_revenue": "#4ecdc4"}
            )
            fig_tactic.update_layout(height=400)
            st.plotly_chart(fig_tactic, use_container_width=True)
        
        with col2:
            # Tactic efficiency
            fig_tactic_eff = px.scatter(
                tactic_data,
                x="ctr",
                y="conversion_rate",
                size="spend",
                color="roas",
                hover_name="tactic",
                title="Tactic Efficiency Analysis",
                color_continuous_scale="RdYlGn"
            )
            fig_tactic_eff.update_layout(height=400)
            st.plotly_chart(fig_tactic_eff, use_container_width=True)

# Campaign Analysis
st.header("🎯 Campaign Performance")

campaign_data = campaign_table(filtered)

# Campaign performance table with enhanced metrics
st.subheader("Top Campaigns by Spend")
campaign_display = campaign_data.head(20)[
    ["campaign", "channel", "tactic", "state", "spend", "attributed_revenue", 
     "roas", "ctr", "conversion_rate", "orders"]
].round(2)

# Format the display
campaign_display["spend"] = campaign_display["spend"].apply(lambda x: f"${x:,.0f}")
campaign_display["attributed_revenue"] = campaign_display["attributed_revenue"].apply(lambda x: f"${x:,.0f}")
campaign_display["roas"] = campaign_display["roas"].apply(lambda x: f"{x:.2f}")
campaign_display["ctr"] = campaign_display["ctr"].apply(lambda x: f"{x:.2f}%")
campaign_display["conversion_rate"] = campaign_display["conversion_rate"].apply(lambda x: f"{x:.2f}%")

st.dataframe(campaign_display, use_container_width=True)

# Campaign scatter plot
fig_campaigns = px.scatter(
    campaign_data.head(50),
    x="spend",
    y="attributed_revenue",
    size="orders",
    color="roas",
    hover_name="campaign",
    hover_data=["channel", "tactic", "state", "ctr", "conversion_rate"],
    title="Campaign Performance: Spend vs Revenue (Top 50)",
    color_continuous_scale="RdYlGn"
)

# Add diagonal line for breakeven
max_spend = campaign_data["spend"].max()
max_revenue = campaign_data["attributed_revenue"].max()
max_val = max(max_spend, max_revenue)

fig_campaigns.add_trace(
    go.Scatter(
        x=[0, max_val],
        y=[0, max_val],
        mode='lines',
        line=dict(dash='dash', color='gray'),
        name='Breakeven Line',
        showlegend=True
    )
)

fig_campaigns.update_layout(height=500)
st.plotly_chart(fig_campaigns, use_container_width=True)

# Funnel Analysis
st.header("🔄 Marketing Funnel Analysis")

funnel_data = funnel_agg(filtered)

# Enhanced funnel visualization
fig_funnel = go.Figure(go.Funnel(
    y=funnel_data["stage"],
    x=funnel_data["value"],
    textinfo="value+percent initial",
    marker=dict(color=["#ff6b6b", "#4ecdc4", "#45b7d1", "#96ceb4"])
))

fig_funnel.update_layout(
    title="Marketing Funnel: Impressions → Clicks → Orders → Revenue",
    height=400
)

st.plotly_chart(fig_funnel, use_container_width=True)

# Funnel conversion rates
st.subheader("Conversion Rates Between Funnel Stages")
funnel_rates = pd.DataFrame({
    "Stage Transition": [
        "Impressions → Clicks",
        "Clicks → Orders", 
        "Orders → Revenue"
    ],
    "Conversion Rate": [
        f"{funnel_data.loc[1, 'conversion_rate']:.2f}%",
        f"{funnel_data.loc[2, 'conversion_rate']:.2f}%",
        f"{funnel_data.loc[3, 'conversion_rate']:.2f}%"
    ]
})

st.dataframe(funnel_rates, use_container_width=True)

# Weekly Trends
st.header("📈 Weekly Performance Trends")

weekly_data = weekly_trends(filtered)

if not weekly_data.empty:
    # Convert week period to string for plotting
    weekly_data["week_str"] = weekly_data["week"].astype(str)
    
    fig_weekly = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Weekly Spend', 'Weekly ROAS', 'Weekly Orders', 'Weekly Conversion Rate'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Weekly spend
    fig_weekly.add_trace(
        go.Bar(x=weekly_data["week_str"], y=weekly_data["spend"], name="Spend"),
        row=1, col=1
    )
    
    # Weekly ROAS
    fig_weekly.add_trace(
        go.Scatter(x=weekly_data["week_str"], y=weekly_data["roas"], name="ROAS", mode="lines+markers"),
        row=1, col=2
    )
    
    # Weekly orders
    fig_weekly.add_trace(
        go.Bar(x=weekly_data["week_str"], y=weekly_data["orders"], name="Orders"),
        row=2, col=1
    )
    
    # Weekly conversion rate
    fig_weekly.add_trace(
        go.Scatter(x=weekly_data["week_str"], y=weekly_data["conversion_rate"], name="Conv Rate", mode="lines+markers"),
        row=2, col=2
    )
    
    fig_weekly.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig_weekly, use_container_width=True)

# Recommendations Section
st.header("💡 Strategic Recommendations")

# Generate recommendations based on data
recommendations = []

# ROAS recommendations
if roas < 2.0:
    recommendations.append("🔴 **Low ROAS Alert**: Current ROAS is below 2.0. Consider optimizing ad creatives, targeting, or reducing spend on low-performing campaigns.")
elif roas > 4.0:
    recommendations.append("🟢 **Excellent ROAS**: ROAS above 4.0 indicates strong performance. Consider scaling successful campaigns.")

# CAC recommendations
if not np.isnan(cac):
    if cac > 100:
        recommendations.append("🔴 **High CAC**: Customer acquisition cost is high. Focus on improving conversion rates and targeting efficiency.")
    elif cac < 50:
        recommendations.append("🟢 **Low CAC**: Customer acquisition cost is efficient. Consider scaling acquisition efforts.")

# LTV:CAC ratio recommendations
if not np.isnan(ltv_cac_ratio):
    if ltv_cac_ratio < 3.0:
        recommendations.append("🔴 **Poor LTV:CAC Ratio**: Ratio below 3:1 indicates unsustainable unit economics. Focus on increasing customer lifetime value.")
    elif ltv_cac_ratio > 5.0:
        recommendations.append("🟢 **Strong LTV:CAC Ratio**: Ratio above 5:1 indicates healthy unit economics. Consider aggressive growth strategies.")

# Channel-specific recommendations
if len(channel_perf) > 1:
    best_channel = channel_perf.iloc[0]
    worst_channel = channel_perf.iloc[-1]
    
    recommendations.append(f"📊 **Channel Optimization**: {best_channel['channel'].title()} shows the best ROAS ({best_channel['roas']:.2f}). Consider reallocating budget from {worst_channel['channel'].title()} (ROAS: {worst_channel['roas']:.2f}).")

# Attribution recommendations
if not np.isnan(attribution_rate):
    if attribution_rate < 30:
        recommendations.append("🔍 **Attribution Gap**: Less than 30% of revenue is attributed to marketing. Consider improving attribution tracking or increasing marketing investment.")
    elif attribution_rate > 70:
        recommendations.append("📈 **High Attribution**: Over 70% of revenue is attributed to marketing. Ensure attribution models are accurate and not double-counting.")

if recommendations:
    for rec in recommendations:
        st.markdown(f"<div class='insight-box'>{rec}</div>", unsafe_allow_html=True)
else:
    st.info("No specific recommendations generated. Overall performance appears balanced.")

# Export functionality
st.sidebar.header("📤 Export Data")
csv = filtered.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    "Download Filtered Data", 
    csv, 
    "marketing_intelligence_data.csv", 
    "text/csv"
)

# Campaign data export
campaign_csv = campaign_data.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    "Download Campaign Analysis", 
    campaign_csv, 
    "campaign_performance.csv", 
    "text/csv"
)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    <p>📊 Marketing Intelligence Dashboard</p>
    <p>Built for Assessment 1</p>
    <p>Powered by Streamlit & Plotly</p>
</div>
""", unsafe_allow_html=True)

# Data summary in sidebar
st.sidebar.header("📋 Data Summary")
st.sidebar.metric("Total Days", len(filtered))
st.sidebar.metric("Channels", len(channel_perf))
st.sidebar.metric("Campaigns", len(campaign_data))
if not state_data.empty:
    st.sidebar.metric("States", len(state_data))
if not tactic_data.empty:
    st.sidebar.metric("Tactics", len(tactic_data))