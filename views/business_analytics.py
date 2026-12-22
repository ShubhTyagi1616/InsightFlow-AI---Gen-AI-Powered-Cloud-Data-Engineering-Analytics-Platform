
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services.database import check_connection

from services.analytics import (
    get_cities,
    get_date_range,
    get_executive_kpis,
    get_monthly_revenue,
    get_all_city_performance,
    get_revenue_growth
)


# =========================================
# 1. GLOBAL DASHBOARD STYLING
# =========================================

BLUE = "#2563EB"
TEAL = "#0D9488"
PURPLE = "#7C3AED"
AMBER = "#F59E0B"
NAVY = "#0F172A"
SLATE = "#64748B"
GREEN = "#16A34A"
RED = "#DC2626"

PALETTE = [
    BLUE,
    TEAL,
    PURPLE,
    AMBER,
    "#0891B2",
    "#6366F1",
    "#475569",
    "#94A3B8"
]


# =========================================
# 2. CACHED DATA SERVICES
# =========================================

@st.cache_data(ttl=300)
def load_filter_options():
    return get_cities(), get_date_range()


@st.cache_data(ttl=300)
def load_dashboard(cities, start_date, end_date):

    kpis = get_executive_kpis(
        cities,
        start_date,
        end_date
    )

    monthly = get_monthly_revenue(
        cities,
        start_date,
        end_date
    )

    city_data = get_all_city_performance(
        cities,
        start_date,
        end_date
    )

    growth = get_revenue_growth(cities)

    return kpis, monthly, city_data, growth


# =========================================
# 3. FORMATTING HELPERS
# =========================================

def format_number(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.0f}"


def format_currency(value):

    if pd.isna(value):
        return "N/A"

    return f"₹{value:,.2f}"


def format_crore(value):

    if pd.isna(value):
        return "N/A"

    return f"₹{value / 10_000_000:,.2f} Cr"


def format_percent(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def format_growth(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:+.2f}%"


# =========================================
# 4. PROFESSIONAL KPI CARD
# =========================================

def render_kpi(
    label,
    value,
    description,
    color=BLUE
):

    st.markdown(
        f"""
        <div style="
            background:#FFFFFF;
            border:1px solid #E2E8F0;
            border-top:4px solid {color};
            border-radius:12px;
            padding:20px;
            min-height:145px;
            box-shadow:0 3px 10px
                rgba(15,23,42,0.05);
            margin-bottom:12px;
        ">
            <div style="
                font-size:13px;
                font-weight:600;
                color:#64748B;
            ">
                {label}
            </div>
            <div style="
                font-size:clamp(19px,2vw,28px);
                font-weight:700;
                color:{color};
                margin-top:10px;
                overflow-wrap:anywhere;
            ">
                {value}
            </div>
            <div style="
                font-size:12px;
                color:#64748B;
                margin-top:8px;
            ">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================
# 5. GLOBAL PLOTLY CHART DESIGN
# =========================================

def style_chart(fig, height=350):

    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            size=12,
            color=NAVY
        ),
        margin=dict(
            l=20,
            r=20,
            t=25,
            b=25
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_size=13,
            font_color=NAVY
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#E2E8F0",
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
        automargin=True
    )

    return fig


def show_chart(fig, key):

    st.plotly_chart(
        style_chart(fig),
        width="stretch",
        key=key,
        config={
            "displaylogo": False,
            "responsive": True
        }
    )


# =========================================
# 6. DASHBOARD HEADER
# =========================================

st.markdown(
    """
    <div style="
        background:linear-gradient(
            120deg,#0F172A,#1E3A8A
        );
        border-radius:14px;
        padding:28px;
        margin-bottom:20px;
    ">
        <div style="
            color:#93C5FD;
            font-size:12px;
            font-weight:600;
            letter-spacing:1.5px;
        ">
            INSIGHTFLOW AI | BUSINESS INTELLIGENCE
        </div>
        <h1 style="
            color:#FFFFFF;
            font-size:32px;
            margin:10px 0;
        ">
            Business Analytics
        </h1>
        <p style="
            color:#CBD5E1;
            font-size:15px;
            margin:0;
        ">
            Executive performance, revenue trends,
            market intelligence and operational
            efficiency.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================
# 7. DATABASE AND FILTER OPTIONS
# =========================================

try:

    if not check_connection():
        st.error("Analytics database is unavailable.")
        st.stop()

    cities, date_range = load_filter_options()

    min_date, max_date = date_range

except Exception:

    st.error(
        "Unable to load analytical data. "
        "Please check the DuckDB database."
    )

    st.stop()


# =========================================
# 8. DYNAMIC SIDEBAR FILTERS
# =========================================

def reset_filters():

    st.session_state["analytics_cities"] = []

    st.session_state["analytics_dates"] = (
        min_date,
        max_date
    )


with st.sidebar:

    st.divider()

    st.header("Analytics Filters")

    selected_cities = st.multiselect(
        "Select Cities",
        options=cities,
        default=[],
        key="analytics_cities",
        placeholder="All cities"
    )

    selected_dates = st.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="analytics_dates"
    )

    st.button(
        "Reset Filters",
        on_click=reset_filters,
        width="stretch"
    )

    st.caption(
        "Source: Validated Snowflake "
        "analytical snapshot"
    )


if len(selected_dates) != 2:

    st.info(
        "Please select both a start date "
        "and an end date."
    )

    st.stop()


start_date, end_date = selected_dates


# =========================================
# 9. LOAD FILTERED ANALYTICS
# =========================================

try:

    kpi_df, monthly, city_data, growth = (
        load_dashboard(
            tuple(selected_cities),
            start_date,
            end_date
        )
    )

    metrics = kpi_df.iloc[0].to_dict()

except Exception:

    st.error(
        "Unable to execute analytical queries."
    )

    st.stop()


monthly = monthly.copy()
city_data = city_data.copy()
growth = growth.copy()

monthly["revenue_month"] = pd.to_datetime(
    monthly["revenue_month"]
)

growth["revenue_month"] = pd.to_datetime(
    growth["revenue_month"]
)


# =========================================
# 10. COMPLETE-MONTH GROWTH ANALYSIS
# =========================================

# Revenue charts support partial months.
# Growth comparisons use complete calendar
# months within the selected date range.

growth["month_end"] = (
    growth["revenue_month"]
    + pd.offsets.MonthEnd(0)
)

selected_growth = growth.loc[
    (
        growth["revenue_month"]
        >= pd.Timestamp(start_date)
    )
    &
    (
        growth["month_end"]
        <= pd.Timestamp(end_date)
    )
].copy()

# Exclude comparisons against incomplete
# months at the beginning of the dataset.

previous_month_start = (
    selected_growth["revenue_month"]
    - pd.DateOffset(months=1)
)

previous_year_start = (
    selected_growth["revenue_month"]
    - pd.DateOffset(years=1)
)

selected_growth.loc[
    previous_month_start < pd.Timestamp(min_date),
    "revenue_growth_mom"
] = float("nan")

selected_growth.loc[
    previous_year_start < pd.Timestamp(min_date),
    "revenue_growth_yoy"
] = float("nan")


if selected_growth.empty:

    mom_growth = float("nan")
    yoy_growth = float("nan")
    growth_period = "No complete month selected"

else:

    latest_month = selected_growth.iloc[-1]

    mom_growth = latest_month[
        "revenue_growth_mom"
    ]

    yoy_growth = latest_month[
        "revenue_growth_yoy"
    ]

    growth_period = latest_month[
        "revenue_month"
    ].strftime("%B %Y")


# =========================================
# 11. ACTIVE FILTER SUMMARY
# =========================================

city_summary = (
    f"{len(selected_cities)} selected cities"
    if selected_cities
    else "All cities"
)

st.caption(
    f"Market: {city_summary} | "
    f"Period: {start_date:%d %b %Y} "
    f"to {end_date:%d %b %Y}"
)


# =========================================
# 12. EXECUTIVE KPI CARDS
# =========================================

st.header("Executive Performance Overview")

row1 = st.columns(4)

with row1[0]:

    render_kpi(
        "Total GMV",
        format_crore(metrics["total_gmv"]),
        "Delivered order revenue",
        BLUE
    )

with row1[1]:

    render_kpi(
        "Total Orders",
        format_number(metrics["total_orders"]),
        "Orders in selected period",
        TEAL
    )

with row1[2]:

    render_kpi(
        "Delivered Orders",
        format_number(
            metrics["delivered_orders"]
        ),
        "Successfully fulfilled orders",
        PURPLE
    )

with row1[3]:

    render_kpi(
        "Average Order Value",
        format_currency(
            metrics["average_order_value"]
        ),
        "Revenue per delivered order",
        AMBER
    )


row2 = st.columns(4)

with row2[0]:

    render_kpi(
        "Delivery Success Rate",
        format_percent(
            metrics["delivery_success_rate"]
        ),
        "Delivered orders / total orders",
        GREEN
    )

with row2[1]:

    render_kpi(
        "Cancellation Rate",
        format_percent(
            metrics["cancellation_rate"]
        ),
        "Weighted cancellation rate",
        RED
    )

with row2[2]:

    render_kpi(
        "MoM Revenue Growth",
        format_growth(mom_growth),
        growth_period,
        SLATE if pd.isna(mom_growth)
        else GREEN if mom_growth >= 0
        else RED
    )

with row2[3]:

    render_kpi(
        "YoY Revenue Growth",
        format_growth(yoy_growth),
        growth_period,
        SLATE if pd.isna(yoy_growth)
        else GREEN if yoy_growth >= 0
        else RED
    )


st.caption(
    "Growth KPIs represent the latest complete "
    "calendar month in the selected period, "
    "compared with the previous month or year."
)

if monthly.empty or metrics["total_orders"] == 0:

    st.info(
        "No orders are available for "
        "the selected filters."
    )

    st.stop()


# =========================================
# 13. REVENUE AND ORDER TRENDS
# =========================================

st.divider()

st.header("Revenue & Order Trends")

monthly["revenue_crore"] = (
    monthly["revenue"].astype(float)
    / 10_000_000
)

col1, col2 = st.columns(2)


# Chart 1: Monthly Revenue Trend

with col1:

    with st.container(border=True):

        st.subheader("Monthly Revenue Trend")

        st.caption(
            "Delivered order revenue over time"
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=monthly["revenue_month"],
                y=monthly["revenue_crore"],
                mode="lines+markers",
                name="Revenue",
                line=dict(
                    color=BLUE,
                    width=3
                ),
                marker=dict(size=6),
                fill="tozeroy",
                fillcolor="rgba(37,99,235,0.10)",
                hovertemplate=(
                    "%{x|%B %Y}<br>"
                    "Revenue: ₹%{y:,.2f} Cr"
                    "<extra></extra>"
                )
            )
        )

        fig.update_yaxes(
            title="Revenue (₹ Cr)"
        )

        fig.update_xaxes(
            tickformat="%b %Y"
        )

        show_chart(fig, "monthly_revenue")


# Chart 2: Monthly Order Trends

with col2:

    with st.container(border=True):

        st.subheader("Monthly Order Trends")

        st.caption(
            "Total orders versus delivered orders"
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=monthly["revenue_month"],
                y=monthly["orders"],
                name="Total Orders",
                marker_color=BLUE,
                hovertemplate=(
                    "%{x|%B %Y}<br>"
                    "Total Orders: %{y:,.0f}"
                    "<extra></extra>"
                )
            )
        )

        fig.add_trace(
            go.Bar(
                x=monthly["revenue_month"],
                y=monthly["delivered_orders"],
                name="Delivered Orders",
                marker_color=TEAL,
                hovertemplate=(
                    "%{x|%B %Y}<br>"
                    "Delivered: %{y:,.0f}"
                    "<extra></extra>"
                )
            )
        )

        fig.update_layout(
            barmode="group"
        )

        fig.update_yaxes(title="Orders")

        fig.update_xaxes(
            tickformat="%b %Y"
        )

        show_chart(fig, "monthly_orders")


# =========================================
# 14. CITY-LEVEL PERFORMANCE
# =========================================

st.divider()

st.header("Market & City Performance")

city_data["revenue_crore"] = (
    city_data["revenue"].astype(float)
    / 10_000_000
)

city_data["CITY"] = (
    city_data["CITY"]
    .fillna("Unknown City")
    .astype(str)
)

top_cities = (
    city_data
    .nlargest(10, "revenue_crore")
    .sort_values("revenue_crore")
)

col1, col2 = st.columns(2)


# Chart 3: Top 10 Cities

with col1:

    with st.container(border=True):

        st.subheader("Top 10 Cities by Revenue")

        st.caption(
            "Highest revenue-generating markets"
        )

        fig = px.bar(
            top_cities,
            x="revenue_crore",
            y="CITY",
            orientation="h",
            color_discrete_sequence=[BLUE],
            labels={
                "revenue_crore": "Revenue (₹ Cr)",
                "CITY": "City"
            }
        )

        fig.update_traces(
            hovertemplate=(
                "%{y}<br>"
                "Revenue: ₹%{x:,.2f} Cr"
                "<extra></extra>"
            )
        )

        fig.update_yaxes(title=None)

        show_chart(fig, "top_cities")


# Chart 4: Revenue Distribution Treemap

with col2:

    with st.container(border=True):

        st.subheader("Revenue by City")

        st.caption(
            "Relative contribution of each market"
        )

        treemap_data = city_data.loc[
            city_data["revenue_crore"] > 0
        ]

        if treemap_data.empty:

            st.info(
                "No positive revenue available."
            )

        else:

            fig = px.treemap(
                treemap_data,
                path=["CITY"],
                values="revenue_crore",
                color="revenue_crore",
                color_continuous_scale=[
                    "#DBEAFE",
                    "#60A5FA",
                    BLUE,
                    "#1E3A8A"
                ]
            )

            fig.update_traces(
                textinfo="label+percent root",
                hovertemplate=(
                    "%{label}<br>"
                    "Revenue: ₹%{value:,.2f} Cr"
                    "<extra></extra>"
                )
            )

            fig.update_layout(
                coloraxis_showscale=False
            )

            show_chart(
                fig,
                "revenue_treemap"
            )


# =========================================
# 15. REVENUE GROWTH ANALYTICS
# =========================================

st.divider()

st.header("Revenue Growth Analysis")

st.caption(
    "Only complete calendar months are used "
    "for comparable growth calculations."
)

col1, col2 = st.columns(2)


# Chart 5: MoM Revenue Growth

with col1:

    with st.container(border=True):

        st.subheader(
            "Month-over-Month Revenue Growth"
        )

        mom_data = selected_growth.dropna(
            subset=["revenue_growth_mom"]
        )

        if mom_data.empty:

            st.info(
                "Insufficient monthly comparison "
                "data for the selected period."
            )

        else:

            colors = [
                GREEN if value >= 0 else RED
                for value in
                mom_data["revenue_growth_mom"]
            ]

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=mom_data["revenue_month"],
                    y=mom_data["revenue_growth_mom"],
                    marker_color=colors,
                    hovertemplate=(
                        "%{x|%B %Y}<br>"
                        "MoM Growth: %{y:+.2f}%"
                        "<extra></extra>"
                    )
                )
            )

            fig.add_hline(
                y=0,
                line_color=SLATE,
                line_dash="dash"
            )

            fig.update_yaxes(
                title="Growth (%)",
                ticksuffix="%"
            )

            fig.update_xaxes(
                tickformat="%b %Y"
            )

            show_chart(fig, "mom_growth")


# Chart 6: YoY Revenue Growth

with col2:

    with st.container(border=True):

        st.subheader(
            "Year-over-Year Revenue Growth"
        )

        yoy_data = selected_growth.dropna(
            subset=["revenue_growth_yoy"]
        )

        if yoy_data.empty:

            st.info(
                "Insufficient previous-year "
                "comparison data."
            )

        else:

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=selected_growth["revenue_month"],
                    y=selected_growth["revenue_growth_yoy"],
                    mode="lines+markers",
                    connectgaps=False,
                    line=dict(
                        color=PURPLE,
                        width=3
                    ),
                    marker=dict(size=7),
                    hovertemplate=(
                        "%{x|%B %Y}<br>"
                        "YoY Growth: %{y:+.2f}%"
                        "<extra></extra>"
                    )
                )
            )

            fig.add_hline(
                y=0,
                line_color=SLATE,
                line_dash="dash"
            )

            fig.update_yaxes(
                title="Growth (%)",
                ticksuffix="%"
            )

            fig.update_xaxes(
                tickformat="%b %Y"
            )

            show_chart(fig, "yoy_growth")


# =========================================
# 16. DYNAMIC BUSINESS INSIGHTS
# =========================================

st.divider()

st.header("Business Insights")

st.caption(
    "Automatically calculated from "
    "the selected analytical data."
)

insight1, insight2, insight3 = st.columns(3)


with insight1:

    with st.container(border=True):

        st.markdown("#### Leading Market")

        if not city_data.empty:

            top_city = city_data.loc[
                city_data["revenue_crore"].idxmax()
            ]

            st.metric(
                "Highest Revenue City",
                top_city["CITY"]
            )

            st.write(
                f"Generated "
                f"{format_crore(top_city['revenue'])} "
                f"in delivered order revenue."
            )

        else:

            st.write("No city data available.")


with insight2:

    with st.container(border=True):

        st.markdown("#### Peak Revenue Month")

        peak_month = monthly.loc[
            monthly["revenue_crore"].idxmax()
        ]

        st.metric(
            "Highest Revenue Period",
            peak_month[
                "revenue_month"
            ].strftime("%b %Y")
        )

        st.write(
            f"Generated "
            f"{format_crore(peak_month['revenue'])} "
            f"within the selected date range."
        )


with insight3:

    with st.container(border=True):

        st.markdown("#### Operational Performance")

        success_rate = metrics[
            "delivery_success_rate"
        ]

        st.metric(
            "Delivery Success Rate",
            format_percent(success_rate)
        )

        st.write(
            f"{format_number(metrics['delivered_orders'])} "
            f"of "
            f"{format_number(metrics['total_orders'])} "
            f"orders were delivered successfully."
        )


if not pd.isna(mom_growth):

    if mom_growth > 0:

        st.success(
            f"Revenue increased by "
            f"{mom_growth:.2f}% in "
            f"{growth_period} compared with "
            f"the previous month."
        )

    elif mom_growth < 0:

        st.warning(
            f"Revenue declined by "
            f"{abs(mom_growth):.2f}% in "
            f"{growth_period} compared with "
            f"the previous month."
        )

    else:

        st.info(
            f"Revenue remained unchanged "
            f"in {growth_period}."
        )


# =========================================
# 17. ANALYTICAL DATA EXPLORER
# =========================================

st.divider()

st.header("Analytical Data Explorer")

with st.expander("View Monthly Revenue Data"):

    st.dataframe(
        monthly,
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Monthly Revenue CSV",
        data=monthly.to_csv(index=False),
        file_name="monthly_revenue.csv",
        mime="text/csv",
        key="download_monthly"
    )


with st.expander("View City Performance Data"):

    st.dataframe(
        city_data,
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download City Performance CSV",
        data=city_data.to_csv(index=False),
        file_name="city_performance.csv",
        mime="text/csv",
        key="download_cities"
    )


with st.expander("View Revenue Growth Data"):

    st.dataframe(
        selected_growth.drop(
            columns=["month_end"],
            errors="ignore"
        ),
        hide_index=True,
        width="stretch"
    )


# =========================================
# 18. DASHBOARD FOOTER
# =========================================

st.divider()

st.caption(
    "InsightFlow AI | Business Analytics "
    "| Powered by DuckDB and Streamlit "
    "| Historical Analytical Snapshot"
)
