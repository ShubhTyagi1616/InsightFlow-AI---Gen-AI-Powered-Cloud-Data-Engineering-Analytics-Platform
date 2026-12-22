
import pandas as pd
import streamlit as st

from services.analytics import get_executive_kpis


@st.cache_data(ttl=300)
def load_platform_metrics():
    return get_executive_kpis().iloc[0].to_dict()


def format_percent(value):
    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def render_home():

    # -----------------------------------------
    # HERO SECTION
    # -----------------------------------------

    st.caption(
        "CLOUD DATA ENGINEERING • BUSINESS INTELLIGENCE "
        "• GENERATIVE AI"
    )

    st.title("InsightFlow AI")

    st.subheader(
        "Transforming Complex Data into "
        "Intelligent Business Decisions"
    )

    st.markdown(
        """
        An end-to-end cloud data engineering and
        AI-powered analytics platform that transforms
        large-scale food delivery data into actionable
        business intelligence through automated data
        pipelines, analytical data models, interactive
        dashboards and generative AI capabilities.
        """
    )

    st.caption(
        "Powered by AWS, Snowflake, Apache Airflow, "
        "dbt, DuckDB, Power BI and Gemini AI."
    )

    st.divider()

    # -----------------------------------------
    # BUSINESS IMPACT
    # -----------------------------------------

    st.header("Business Impact at a Glance")

    try:
        metrics = load_platform_metrics()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Orders Analyzed",
            f"{metrics['total_orders']:,.0f}"
        )

        col2.metric(
            "Total GMV",
            f"₹{metrics['total_gmv'] / 10_000_000:,.2f} Cr"
        )

        col3.metric(
            "Delivered Orders",
            f"{metrics['delivered_orders']:,.0f}"
        )

        col4, col5, col6 = st.columns(3)

        aov = metrics["average_order_value"]

        col4.metric(
            "Average Order Value",
            "N/A" if pd.isna(aov) else f"₹{aov:,.2f}"
        )

        col5.metric(
            "Delivery Success Rate",
            format_percent(
                metrics["delivery_success_rate"]
            )
        )

        col6.metric(
            "Cancellation Rate",
            format_percent(
                metrics["cancellation_rate"]
            )
        )

        st.caption(
            "Metrics calculated dynamically from "
            "the validated analytical snapshot."
        )

    except Exception:
        st.warning(
            "Business metrics are temporarily unavailable."
        )

    st.divider()

    # -----------------------------------------
    # PLATFORM CAPABILITIES
    # -----------------------------------------

    st.header("Platform Capabilities")

    capabilities = [
        (
            "☁️ Cloud Data Engineering",
            "AWS S3, Snowflake and automated data "
            "ingestion pipelines for scalable "
            "analytical data processing."
        ),
        (
            "⚙️ Data Transformation",
            "Apache Airflow orchestration and dbt "
            "models for transforming raw datasets "
            "into business-ready analytical marts."
        ),
        (
            "📊 Business Intelligence",
            "Interactive Streamlit analytics and "
            "Power BI dashboards for revenue, "
            "orders and operational performance."
        ),
        (
            "🧠 AI Review Intelligence",
            "Gemini-enriched customer review analytics "
            "for sentiment, topics and operational "
            "issue identification."
        ),
        (
            "💬 AI Analytics Assistant",
            "Planned RAG-powered assistant and natural "
            "language to SQL capabilities for "
            "conversational data exploration."
        ),
        (
            "🗄️ Hybrid Analytics",
            "Portable DuckDB analytical snapshots "
            "that support business analytics "
            "without live Snowflake connectivity."
        )
    ]

    for index in range(0, len(capabilities), 3):

        columns = st.columns(3)

        for column, capability in zip(
            columns,
            capabilities[index:index + 3]
        ):

            title, description = capability

            with column:
                with st.container(border=True):
                    st.markdown(f"### {title}")
                    st.write(description)

    st.divider()

    # -----------------------------------------
    # TECHNOLOGY STACK
    # -----------------------------------------

    st.header("Technology Stack")

    st.caption(
        "Modern technologies powering the "
        "InsightFlow AI platform"
    )

    stack = [
        {
            "title": "☁️ Cloud Infrastructure",
            "color": "#2563EB",
            "description": (
                "Scalable cloud storage and "
                "data warehousing"
            ),
            "tools": [
                "AWS S3", "AWS IAM", "Snowflake"
            ]
        },
        {
            "title": "⚙️ Data Engineering",
            "color": "#0D9488",
            "description": (
                "Automated ingestion, orchestration "
                "and transformation"
            ),
            "tools": [
                "Python", "Apache Airflow", "dbt", "SQL"
            ]
        },
        {
            "title": "📊 Analytics & Visualization",
            "color": "#D97706",
            "description": (
                "Interactive business intelligence "
                "and analytical processing"
            ),
            "tools": [
                "DuckDB", "Power BI",
                "Streamlit", "Plotly"
            ]
        },
        {
            "title": "🧠 Artificial Intelligence",
            "color": "#7C3AED",
            "description": (
                "Generative AI and conversational "
                "analytics"
            ),
            "tools": [
                "Gemini API", "Embeddings",
                "RAG", "Text-to-SQL"
            ]
        }
    ]

    for index in range(0, len(stack), 2):

        columns = st.columns(2)

        for column, item in zip(
            columns, stack[index:index + 2]
        ):

            tags = "".join(
                f'<span style="'
                f'display:inline-block;'
                f'background:#F1F5F9;'
                f'border:1px solid #E2E8F0;'
                f'border-radius:7px;'
                f'padding:7px 12px;'
                f'margin:4px;'
                f'font-size:13px;'
                f'font-weight:600;'
                f'color:#334155;">'
                f'{tool}</span>'
                for tool in item["tools"]
            )

            with column:

                st.markdown(
                    f"""
                    <div style="
                        background:#FFFFFF;
                        border:1px solid #E2E8F0;
                        border-top:4px solid {item['color']};
                        border-radius:12px;
                        padding:22px;
                        min-height:210px;
                        margin-bottom:16px;
                        box-shadow:0 3px 10px
                            rgba(15,23,42,0.05);
                    ">
                        <h4 style="
                            color:#0F172A;
                            margin:0 0 12px 0;
                        ">
                            {item['title']}
                        </h4>
                        <p style="
                            color:#64748B;
                            font-size:14px;
                        ">
                            {item['description']}
                        </p>
                        <div>{tags}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.divider()


    # -----------------------------------------
    # DATA ARCHITECTURE
    # -----------------------------------------


    st.header("End-to-End Data Architecture")

    st.caption(
        "From raw data ingestion to intelligent "
        "business insights"
    )

    with st.container(border=True):

        st.graphviz_chart(
            r'''
            digraph InsightFlow {

                graph [
                    rankdir=TB,
                    bgcolor="#FFFFFF",
                    pad="0.4",
                    nodesep="0.45",
                    ranksep="0.55",
                    splines=ortho
                ];

                node [
                    shape=box,
                    style="rounded,filled",
                    fontname="Arial",
                    fontsize=13,
                    fontcolor="#0F172A",
                    penwidth=1.5,
                    margin="0.25,0.18",
                    width=3.1
                ];

                edge [
                    color="#94A3B8",
                    penwidth=1.6,
                    arrowsize=0.8
                ];

                airflow [
                    label="Apache Airflow\nScheduling & Orchestration",
                    fillcolor="#F1F5F9",
                    color="#64748B",
                    style="rounded,filled,dashed"
                ];

                source [
                    label="Zomato Data Sources\nOrders | Customers | Reviews",
                    fillcolor="#F8FAFC",
                    color="#64748B"
                ];

                s3 [
                    label="AWS S3 + IAM\nCloud Storage & Security",
                    fillcolor="#FFF7ED",
                    color="#D97706"
                ];

                snowflake [
                    label="Snowflake Data Warehouse\nRAW | STAGING",
                    fillcolor="#EFF6FF",
                    color="#2563EB"
                ];

                dbt [
                    label="Python + dbt\nData Transformation",
                    fillcolor="#F0FDFA",
                    color="#0D9488"
                ];

                gemini [
                    label="Gemini API\nAI Review Enrichment",
                    fillcolor="#F5F3FF",
                    color="#7C3AED"
                ];

                marts [
                    label="Analytical Data Marts\nBusiness-Ready Aggregations",
                    fillcolor="#EFF6FF",
                    color="#2563EB"
                ];

                powerbi [
                    label="Power BI\nExecutive Dashboards",
                    fillcolor="#FFFBEB",
                    color="#D97706"
                ];

                duckdb [
                    label="DuckDB\nPortable Analytical Snapshot",
                    fillcolor="#FEFCE8",
                    color="#CA8A04"
                ];

                streamlit [
                    label="InsightFlow AI - Streamlit\nInteractive Business Analytics",
                    fillcolor="#F0FDFA",
                    color="#0D9488",
                    penwidth=2
                ];

                assistant [
                    label="AI Assistant - Planned Integration\nRAG | Natural Language to SQL",
                    fillcolor="#F5F3FF",
                    color="#7C3AED",
                    style="rounded,filled,dashed"
                ];

                source -> s3;
                s3 -> snowflake;
                snowflake -> dbt;
                dbt -> marts;

                dbt -> gemini;
                gemini -> marts;

                airflow -> snowflake [
                    style=dashed,
                    constraint=false
                ];

                airflow -> dbt [
                    style=dashed,
                    constraint=false
                ];

                airflow -> gemini [
                    style=dashed,
                    constraint=false
                ];

                marts -> powerbi;
                marts -> duckdb;

                duckdb -> streamlit;

                powerbi -> streamlit [
                    style=dashed
                ];

                streamlit -> assistant [
                    style=dashed
                ];

                { rank=same; airflow; source; }
                { rank=same; dbt; gemini; }
                { rank=same; powerbi; duckdb; }

            }
            ''',
            use_container_width=True
        )

        st.caption(
            "Solid arrows represent data flow. "
            "Dashed arrows represent orchestration, "
            "Power BI preview integration or "
            "planned application features."
        )

    st.info(
        "The hybrid architecture separates cloud "
        "data processing from public analytics. "
        "Snowflake powers the original data pipeline, "
        "while DuckDB enables independent analytics "
        "without an active cloud warehouse connection."
    )

    st.divider()


    # -----------------------------------------
    # FOOTER
    # -----------------------------------------

    st.caption(
        "InsightFlow AI | Cloud Data Engineering "
        "& Generative AI Analytics Platform"
    )
