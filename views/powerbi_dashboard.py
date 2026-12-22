
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

PREVIEW_DIR = ROOT / "powerbi" / "previews"


# ----------------------------------------
# Page header
# ----------------------------------------

st.html("""
<div style="
    background: linear-gradient(
        120deg, #0F172A, #1E3A8A
    );
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 22px;
    color: white;
">
    <div style="
        font-size: 12px;
        letter-spacing: 2px;
        color: #93C5FD;
        font-weight: 600;
    ">
        INSIGHTFLOW AI / BUSINESS INTELLIGENCE
    </div>

    <h1 style="
        color: white;
        margin: 10px 0;
        font-size: 32px;
    ">
        Power BI Executive Dashboard
    </h1>

    <p style="
        color: #CBD5E1;
        margin: 0;
        font-size: 15px;
    ">
        Enterprise business reporting powered by
        Snowflake, dbt and Microsoft Power BI.
    </p>
</div>
""")


# ----------------------------------------
# Report overview
# ----------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("Business KPIs", "8")
col2.metric("Analytical Visuals", "6")
col3.metric("Core Data Marts", "4")
col4.metric("Reporting Mode", "Import")

st.info(
    "This page presents exported Power BI report previews. "
    "For interactive filtering and live analytical exploration "
    "of the packaged dataset, visit Business Analytics."
)


# ----------------------------------------
# Preview loader
# ----------------------------------------

def find_preview(name):

    candidates = [
        PREVIEW_DIR / f"{name}.png",
        PREVIEW_DIR / f"{name}_page_1.png"
    ]

    for path in candidates:

        if path.is_file():
            return path

    return None


def show_preview(name, title, description):

    st.subheader(title)

    st.write(description)

    path = find_preview(name)

    if path is None:

        st.warning(
            "The approved report preview "
            "is currently unavailable."
        )

        return

    st.image(
        str(path),
        use_container_width=True
    )

    st.caption(
        "High-resolution static export "
        "from Microsoft Power BI."
    )


# ----------------------------------------
# Dashboard previews
# ----------------------------------------

tab1, tab2, tab3 = st.tabs([
    "Executive Overview",
    "City Analysis",
    "Date Range Analysis"
])

with tab1:

    show_preview(
        "Executive_overview",
        "Executive Business Overview",
        (
            "A consolidated view of revenue, orders, "
            "delivery performance, cancellation rate "
            "and business growth."
        )
    )

with tab2:

    show_preview(
        "city_analysis",
        "City-Level Business Performance",
        (
            "Geographical revenue distribution, "
            "city-level order performance and "
            "regional business comparisons."
        )
    )

with tab3:

    show_preview(
        "date_range_analysis",
        "Time-Based Business Analysis",
        (
            "Revenue and order trends for a selected "
            "reporting period, including monthly "
            "and year-over-year growth."
        )
    )


# ----------------------------------------
# Business insights
# ----------------------------------------

st.divider()

st.subheader("Executive Business Insights")

col1, col2 = st.columns(2)

with col1:

    with st.container(border=True):

        st.metric(
            "Total GMV",
            "₹441.82 Cr"
        )

        st.caption(
            "Revenue generated from delivered orders."
        )

    with st.container(border=True):

        st.metric(
            "Average Order Value",
            "₹482.85"
        )

        st.caption(
            "Delivered-order revenue divided "
            "by delivered orders."
        )

with col2:

    with st.container(border=True):

        st.metric(
            "Total Orders",
            "10 Million"
        )

        st.caption(
            "Order records represented in "
            "the analytical warehouse."
        )

    with st.container(border=True):

        st.metric(
            "Delivery Success Rate",
            "91.50%"
        )

        st.caption(
            "Percentage of orders successfully delivered."
        )

st.caption(
    "Metrics represent the reconciled portfolio "
    "dataset snapshot, not live Zomato business data."
)


# ----------------------------------------
# Report engineering
# ----------------------------------------

st.divider()

st.subheader("Power BI Engineering")

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    **Data modeling**

    - Snowflake analytical marts
    - Power Query transformations
    - Dimension-based relationships
    - DAX business measures
    - Date and city filtering
    """)

with col2:

    st.markdown("""
    **Report design**

    - Executive KPI cards
    - Revenue and order trends
    - City performance rankings
    - Month-over-month growth
    - Year-over-year growth
    """)


st.subheader("Report Data Sources")

st.dataframe(
    [
        {
            "Data Mart": "MART_DAILY_CITY_REVENUE",
            "Purpose": "Revenue, orders and growth"
        },
        {
            "Data Mart": "MART_RESTAURANT_PERFORMANCE",
            "Purpose": "Restaurant and cuisine performance"
        },
        {
            "Data Mart": "MART_DELIVERY_SLA",
            "Purpose": "Delivery service-level analytics"
        },
        {
            "Data Mart": "MART_REVIEW_INSIGHTS",
            "Purpose": "Customer sentiment and topics"
        }
    ],
    hide_index=True,
    use_container_width=True
)


# ----------------------------------------
# Interactive analytics navigation
# ----------------------------------------

st.divider()

st.subheader("Explore Interactive Analytics")

st.write(
    "The original Power BI report is maintained privately. "
    "Interactive public analytics are available through "
    "the portable DuckDB-powered dashboard."
)

st.page_link(
    "views/business_analytics.py",
    label="Open Business Analytics",
    icon="📊"
)

st.caption(
    "Power BI report files and warehouse credentials "
    "are not included in the public showcase."
)
