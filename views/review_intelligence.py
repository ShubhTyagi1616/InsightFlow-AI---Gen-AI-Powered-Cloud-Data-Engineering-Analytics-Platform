
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from html import escape

from services.review_analytics import (
    get_review_filter_options,
    get_review_data,
    get_review_kpis
)


# =========================================
# 1. GLOBAL DESIGN CONSTANTS
# =========================================

BLUE = "#2563EB"
TEAL = "#0D9488"
PURPLE = "#7C3AED"
AMBER = "#D97706"
NAVY = "#0F172A"
SLATE = "#64748B"
GREEN = "#16A34A"
RED = "#DC2626"

SENTIMENT_COLORS = {
    "Positive": GREEN,
    "Neutral": SLATE,
    "Negative": RED,
    "Unknown": "#CBD5E1"
}

SENTIMENT_ORDER = [
    "Positive",
    "Neutral",
    "Negative",
    "Unknown"
]


# =========================================
# 2. CACHED ANALYTICAL SERVICES
# =========================================

@st.cache_data(ttl=300)
def load_filter_options():

    return get_review_filter_options()


@st.cache_data(ttl=300)
def load_review_dashboard(
    cities,
    sentiments,
    topics
):

    data = get_review_data(
        cities,
        sentiments,
        topics
    )

    kpis = get_review_kpis(
        cities,
        sentiments,
        topics
    )

    return data, kpis


# =========================================
# 3. FORMATTING HELPERS
# =========================================

def format_number(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.0f}"


def format_percent(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def format_rating(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f} / 5"


# =========================================
# 4. PROFESSIONAL KPI CARDS
# =========================================

def render_kpi(
    label,
    value,
    description,
    color=BLUE
):

    st.html(f"""
        <div style="
            background:#FFFFFF;
            border:1px solid #E2E8F0;
            border-top:4px solid {color};
            border-radius:12px;
            padding:20px;
            min-height:145px;
            margin-bottom:12px;
            box-shadow:0 3px 10px rgba(15,23,42,0.05);
        ">
            <div style="
                font-size:13px;
                font-weight:600;
                color:#64748B;
            ">
                {escape(str(label))}
            </div>

            <div style="
                font-size:clamp(20px,2vw,30px);
                font-weight:700;
                color:{color};
                margin-top:10px;
                overflow-wrap:anywhere;
            ">
                {escape(str(value))}
            </div>

            <div style="
                font-size:12px;
                color:#64748B;
                margin-top:8px;
            ">
                {escape(str(description))}
            </div>
        </div>
    """)
    


# =========================================
# 5. PLOTLY CHART STYLING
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
            t=35,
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
        automargin=True,
        linecolor="#E2E8F0"
    )

    fig.update_yaxes(
        gridcolor="#E2E8F0",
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


def horizontal_bar(
    data,
    x,
    y,
    color,
    x_title
):

    chart_data = (
        data.nlargest(10, x)
        .sort_values(x)
    )

    fig = px.bar(
        chart_data,
        x=x,
        y=y,
        orientation="h",
        color_discrete_sequence=[color]
    )

    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=None)

    return fig


# =========================================
# 6. ENTERPRISE DASHBOARD HEADER
# =========================================


st.html("""
    <div style="
        background:linear-gradient(120deg,#0F172A,#4C1D95);
        border-radius:14px;
        padding:28px;
        margin-bottom:20px;
    ">
        <div style="
            color:#C4B5FD;
            font-size:12px;
            font-weight:600;
            letter-spacing:1.5px;
        ">
            INSIGHTFLOW AI | CUSTOMER INTELLIGENCE
        </div>

        <h1 style="
            color:#FFFFFF;
            font-size:32px;
            margin:10px 0;
        ">
            AI Review Intelligence
        </h1>

        <p style="
            color:#DDD6FE;
            font-size:15px;
            margin:0;
        ">
            Customer sentiment, feedback topics,
            satisfaction indicators and
            operational issue analysis.
        </p>
    </div>
""")

st.caption(
    "Powered by Gemini-enriched review data "
    "and DuckDB analytical processing."
)



# =========================================
# 7. LOAD FILTER OPTIONS
# =========================================

try:

    options = load_filter_options()

except Exception:

    st.error(
        "Unable to load review intelligence data. "
        "Please check the analytical database."
    )

    st.stop()


# =========================================
# 8. DYNAMIC SIDEBAR FILTERS
# =========================================

def reset_review_filters():

    st.session_state["review_cities"] = []

    st.session_state["review_sentiments"] = []

    st.session_state["review_topics"] = []


with st.sidebar:

    st.divider()

    st.header("Review Intelligence Filters")

    selected_cities = st.multiselect(
        "Select Cities",
        options=options["cities"],
        default=[],
        key="review_cities",
        placeholder="All cities"
    )

    selected_sentiments = st.multiselect(
        "Select Sentiments",
        options=options["sentiments"],
        default=[],
        key="review_sentiments",
        placeholder="All sentiments"
    )

    selected_topics = st.multiselect(
        "Select Topics",
        options=options["topics"],
        default=[],
        key="review_topics",
        placeholder="All feedback topics"
    )

    st.button(
        "Reset Review Filters",
        on_click=reset_review_filters,
        width="stretch"
    )

    st.caption(
        "Source: AI-enriched aggregate "
        "review snapshot"
    )


# =========================================
# 9. LOAD FILTERED DATA
# =========================================

try:

    data, kpi_df = load_review_dashboard(
        tuple(selected_cities),
        tuple(selected_sentiments),
        tuple(selected_topics)
    )

    metrics = kpi_df.iloc[0].to_dict()

except Exception:

    st.error(
        "Unable to execute review "
        "intelligence queries."
    )

    st.stop()


data = data.copy()

st.caption(
    f"Cities: "
    f"{len(selected_cities) if selected_cities else 'All'}"
    f" | Sentiments: "
    f"{', '.join(selected_sentiments) if selected_sentiments else 'All'}"
    f" | Topics: "
    f"{len(selected_topics) if selected_topics else 'All'}"
)


# =========================================
# 10. REVIEW INTELLIGENCE KPIs
# =========================================

st.header("Customer Experience Overview")

row1 = st.columns(3)

with row1[0]:

    render_kpi(
        "Total Reviews",
        format_number(metrics["total_reviews"]),
        "Reviews represented in selected groups",
        BLUE
    )

with row1[1]:

    render_kpi(
        "Positive Sentiment",
        format_percent(metrics["positive_rate"]),
        (
            f"{format_number(metrics['positive_reviews'])}"
            " positive reviews"
        ),
        GREEN
    )

with row1[2]:

    render_kpi(
        "Negative Sentiment",
        format_percent(metrics["negative_rate"]),
        (
            f"{format_number(metrics['negative_reviews'])}"
            " negative reviews"
        ),
        RED
    )


row2 = st.columns(3)

with row2[0]:

    render_kpi(
        "Average Star Rating",
        format_rating(
            metrics["weighted_star_rating"]
        ),
        "Review-weighted group rating",
        AMBER
    )

with row2[1]:

    render_kpi(
        "Flagged Issues",
        format_number(
            metrics["total_flagged_issues"]
        ),
        "Issues flagged during enrichment",
        PURPLE
    )

with row2[2]:

    render_kpi(
        "Flagged Issue Rate",
        format_percent(
            metrics["flagged_issue_rate"]
        ),
        "Flagged issues / selected reviews",
        TEAL
    )


score = metrics["weighted_sentiment_score"]

score_text = (
    "N/A"
    if pd.isna(score)
    else f"{score:.4f}"
)

st.caption(
    f"Represented cities: "
    f"{metrics['total_cities']} | "
    f"Feedback topics: "
    f"{metrics['total_topics']} | "
    f"Review-weighted AI sentiment score: "
    f"{score_text}"
)

if data.empty or metrics["total_reviews"] == 0:

    st.info(
        "No reviews are available for "
        "the selected filters."
    )

    st.stop()


# =========================================
# 11. PREPARE CHART AGGREGATIONS
# =========================================

sentiment_data = (
    data.groupby(
        "sentiment",
        as_index=False
    )["reviews"]
    .sum()
)

topic_data = (
    data.groupby(
        "topic",
        as_index=False
    )
    .agg(
        reviews=("reviews", "sum"),
        flagged_issues=("flagged_issues", "sum")
    )
    .sort_values(
        "reviews",
        ascending=False
    )
)

city_totals = (
    data.groupby(
        "city",
        as_index=False
    )["reviews"]
    .sum()
    .sort_values(
        "reviews",
        ascending=False
    )
)

top_city_names = (
    city_totals.head(10)["city"].tolist()
)

city_sentiment = (
    data.loc[
        data["city"].isin(top_city_names)
    ]
    .groupby(
        ["city", "sentiment"],
        as_index=False
    )["reviews"]
    .sum()
)

city_sentiment["city_total"] = (
    city_sentiment.groupby("city")["reviews"]
    .transform("sum")
)

city_sentiment = city_sentiment.loc[
    city_sentiment["city_total"] > 0
].copy()

city_sentiment["percentage"] = (
    100.0
    * city_sentiment["reviews"]
    / city_sentiment["city_total"]
)

negative_topics = (
    data.loc[
        data["sentiment"] == "Negative"
    ]
    .groupby(
        "topic",
        as_index=False
    )["reviews"]
    .sum()
    .sort_values(
        "reviews",
        ascending=False
    )
)

rating_data = data.loc[
    data["avg_star_rating"].notna()
].copy()

rating_data["weighted_rating"] = (
    rating_data["avg_star_rating"]
    * rating_data["reviews"]
)

city_ratings = (
    rating_data.groupby(
        "city",
        as_index=False
    )
    .agg(
        weighted_rating=("weighted_rating", "sum"),
        rated_group_reviews=("reviews", "sum")
    )
)

city_ratings = city_ratings.loc[
    city_ratings["rated_group_reviews"] > 0
].copy()

city_ratings["average_rating"] = (
    city_ratings["weighted_rating"]
    / city_ratings["rated_group_reviews"]
).round(2)

city_ratings = city_ratings.nlargest(
    10,
    "rated_group_reviews"
)


# =========================================
# 12. SENTIMENT AND TOPIC INTELLIGENCE
# =========================================

st.divider()

st.header("Sentiment & Topic Intelligence")

col1, col2 = st.columns(2)


# Chart 1: Sentiment Distribution

with col1:

    with st.container(border=True):

        st.subheader(
            "Customer Sentiment Distribution"
        )

        st.caption(
            "Share of reviews by AI-classified sentiment"
        )

        fig = px.pie(
            sentiment_data,
            names="sentiment",
            values="reviews",
            hole=0.55,
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            category_orders={
                "sentiment": SENTIMENT_ORDER
            }
        )

        fig.update_traces(
            textinfo="percent",
            hovertemplate=(
                "%{label}<br>"
                "Reviews: %{value:,.0f}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            )
        )

        fig.add_annotation(
            text=(
                f"<b>{format_number(metrics['total_reviews'])}</b>"
                "<br>Reviews"
            ),
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(
                size=15,
                color=NAVY
            )
        )

        show_chart(
            fig,
            "review_sentiment_distribution"
        )


# Chart 2: Top Feedback Topics

with col2:

    with st.container(border=True):

        st.subheader("Top Feedback Topics")

        st.caption(
            "Ten most frequently discussed topics"
        )

        fig = horizontal_bar(
            topic_data,
            "reviews",
            "topic",
            BLUE,
            "Number of Reviews"
        )

        fig.update_traces(
            hovertemplate=(
                "%{y}<br>"
                "Reviews: %{x:,.0f}"
                "<extra></extra>"
            )
        )

        show_chart(
            fig,
            "review_top_topics"
        )


# =========================================
# 13. CITY AND ISSUE INTELLIGENCE
# =========================================

st.divider()

st.header("Market & Operational Intelligence")

col1, col2 = st.columns(2)


# Chart 3: City-Level Sentiment

with col1:

    with st.container(border=True):

        st.subheader(
            "City-Level Sentiment Distribution"
        )

        st.caption(
            "Sentiment share in the ten "
            "highest-volume review markets"
        )

        fig = px.bar(
            city_sentiment,
            x="percentage",
            y="city",
            color="sentiment",
            orientation="h",
            barmode="stack",
            color_discrete_map=SENTIMENT_COLORS,
            category_orders={
                "sentiment": SENTIMENT_ORDER,
                "city": top_city_names
            },
            custom_data=["reviews"]
        )

        fig.update_traces(
            hovertemplate=(
                "%{y}<br>"
                "Sentiment share: %{x:.2f}%<br>"
                "Reviews: %{customdata[0]:,.0f}"
            )
        )

        fig.update_xaxes(
            title="Share of Reviews",
            ticksuffix="%",
            range=[0, 100]
        )

        fig.update_yaxes(
            title=None,
            autorange="reversed"
        )

        show_chart(
            fig,
            "review_city_sentiment"
        )


# Chart 4: Flagged Issues by Topic

with col2:

    with st.container(border=True):

        st.subheader("Flagged Issues by Topic")

        st.caption(
            "Topics with the highest "
            "flagged issue counts"
        )

        flagged_data = topic_data.loc[
            topic_data["flagged_issues"] > 0
        ]

        if flagged_data.empty:

            st.info(
                "No flagged issues are available "
                "for the selected filters."
            )

        else:

            fig = horizontal_bar(
                flagged_data,
                "flagged_issues",
                "topic",
                PURPLE,
                "Flagged Issues"
            )

            fig.update_traces(
                hovertemplate=(
                    "%{y}<br>"
                    "Flagged Issues: %{x:,.0f}"
                    "<extra></extra>"
                )
            )

            show_chart(
                fig,
                "review_flagged_topics"
            )


# =========================================
# 14. CUSTOMER SATISFACTION ANALYTICS
# =========================================

st.divider()

st.header("Customer Satisfaction Analysis")

col1, col2 = st.columns(2)


# Chart 5: Average Rating by City

with col1:

    with st.container(border=True):

        st.subheader(
            "Average Star Rating by City"
        )

        st.caption(
            "Review-weighted ratings for the "
            "ten highest-volume rated markets"
        )

        if city_ratings.empty:

            st.info(
                "No customer rating data "
                "is available."
            )

        else:

            fig = horizontal_bar(
                city_ratings,
                "average_rating",
                "city",
                AMBER,
                "Average Rating"
            )

            fig.update_xaxes(
                range=[0, 5]
            )

            fig.update_traces(
                hovertemplate=(
                    "%{y}<br>"
                    "Rating: %{x:.2f} / 5"
                    "<extra></extra>"
                )
            )

            show_chart(
                fig,
                "review_city_ratings"
            )


# Chart 6: Negative Feedback by Topic

with col2:

    with st.container(border=True):

        st.subheader(
            "Negative Feedback by Topic"
        )

        st.caption(
            "Topics generating the largest "
            "volume of negative reviews"
        )

        if negative_topics.empty:

            st.info(
                "No negative reviews are "
                "available for the selected filters."
            )

        else:

            fig = horizontal_bar(
                negative_topics,
                "reviews",
                "topic",
                RED,
                "Negative Reviews"
            )

            fig.update_traces(
                hovertemplate=(
                    "%{y}<br>"
                    "Negative Reviews: %{x:,.0f}"
                    "<extra></extra>"
                )
            )

            show_chart(
                fig,
                "review_negative_topics"
            )


# =========================================
# 15. DYNAMIC CUSTOMER EXPERIENCE INSIGHTS
# =========================================

st.divider()

st.header("Customer Experience Insights")

st.caption(
    "Automatically derived from the "
    "selected AI-enriched review aggregates."
)

insight1, insight2, insight3 = st.columns(3)


with insight1:

    with st.container(border=True):

        st.markdown("#### Most Discussed Topic")

        leading_topic = topic_data.iloc[0]

        st.subheader(
            str(leading_topic["topic"])
        )

        st.metric(
            "Total Reviews",
            format_number(
                leading_topic["reviews"]
            )
        )

        topic_share = (
            100.0
            * leading_topic["reviews"]
            / metrics["total_reviews"]
        )

        st.write(
            f"Represents {topic_share:.2f}% "
            f"of the selected review volume."
        )


with insight2:

    with st.container(border=True):

        st.markdown("#### Leading Negative Topic")

        if negative_topics.empty:

            st.write(
                "No negative reviews in "
                "the selected data."
            )

        else:

            negative_topic = negative_topics.iloc[0]

            st.subheader(
                str(negative_topic["topic"])
            )

            st.metric(
                "Negative Reviews",
                format_number(
                    negative_topic["reviews"]
                )
            )

            st.write(
                "Review this feedback category "
                "for potential customer "
                "experience improvements."
            )


with insight3:

    with st.container(border=True):

        st.markdown("#### Priority Flagged Topic")

        if metrics["total_flagged_issues"] == 0:

            st.write(
                "No flagged issues recorded "
                "in the selected data."
            )

        else:

            flagged_topic = topic_data.loc[
                topic_data["flagged_issues"].idxmax()
            ]

            st.subheader(
                str(flagged_topic["topic"])
            )

            st.metric(
                "Flagged Issues",
                format_number(
                    flagged_topic["flagged_issues"]
                )
            )

            st.write(
                "Highest flagged issue volume "
                "among the selected topics."
            )


positive_rate = metrics["positive_rate"]
negative_rate = metrics["negative_rate"]

if (
    pd.notna(positive_rate)
    and pd.notna(negative_rate)
):

    st.info(
        f"Positive sentiment represents "
        f"{positive_rate:.2f}% of selected reviews, "
        f"while negative sentiment represents "
        f"{negative_rate:.2f}%. "
        f"These figures describe the selected "
        f"review snapshot, not necessarily "
        f"the entire customer population."
    )


# =========================================
# 16. AGGREGATE DATA EXPLORER
# =========================================

st.divider()

st.header("Review Intelligence Data Explorer")

with st.expander(
    "View Sentiment Distribution Data"
):

    st.dataframe(
        sentiment_data,
        hide_index=True,
        width="stretch"
    )


with st.expander(
    "View Feedback Topic Summary"
):

    st.dataframe(
        topic_data,
        hide_index=True,
        width="stretch"
    )


with st.expander(
    "View City Rating Summary"
):

    st.dataframe(
        city_ratings[
            [
                "city",
                "rated_group_reviews",
                "average_rating"
            ]
        ],
        hide_index=True,
        width="stretch"
    )


# =========================================
# 17. METHODOLOGY AND LIMITATIONS
# =========================================

with st.expander(
    "Understanding AI Review Intelligence"
):

    st.markdown("""
    **Data source**

    AI-enriched customer review aggregates
    generated by the original Gemini and dbt
    data pipeline.

    **Sentiment percentages**

    Review counts within each sentiment
    category divided by the total number
    of selected reviews.

    **Average star rating**

    A review-weighted average of available
    group-level star ratings.

    **Flagged issue rate**

    Flagged issue counts divided by the
    selected review count.

    **Data coverage**

    The dashboard represents the available
    enriched analytical snapshot. It does
    not imply that every original customer
    review has been enriched.

    **Limitations**

    AI sentiment classification can contain
    errors. The current snapshot does not
    contain individual review text or
    review-level dates.
    """)


# =========================================
# 18. DASHBOARD FOOTER
# =========================================

st.divider()

st.caption(
    "InsightFlow AI | AI Review Intelligence "
    "| Gemini-Enriched Analytics "
    "| Powered by DuckDB and Streamlit"
)
