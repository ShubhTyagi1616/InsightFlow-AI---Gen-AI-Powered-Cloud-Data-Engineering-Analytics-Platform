
import streamlit as st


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
        INSIGHTFLOW AI / DATA ENGINEERING
    </div>

    <h1 style="
        color: white;
        margin: 10px 0;
        font-size: 32px;
    ">
        Data Pipeline Architecture
    </h1>

    <p style="
        color: #CBD5E1;
        margin: 0;
        font-size: 15px;
    ">
        End-to-end cloud data engineering,
        business intelligence and generative AI.
    </p>
</div>
""")


# ----------------------------------------
# Architecture overview
# ----------------------------------------

st.subheader("End-to-End System Architecture")

st.graphviz_chart("""
digraph InsightFlow {

    graph [
        rankdir=TB,
        bgcolor="transparent",
        pad=0.3,
        nodesep=0.4,
        ranksep=0.6
    ];

    node [
        shape=box,
        style="rounded,filled",
        fontname="Arial",
        fontsize=11,
        color="#CBD5E1",
        fillcolor="#FFFFFF",
        fontcolor="#0F172A",
        margin="0.2,0.12"
    ];

    edge [
        color="#64748B",
        arrowsize=0.7
    ];

    source [
        label="Zomato Dataset\\nOrders, Restaurants, Reviews",
        fillcolor="#F1F5F9"
    ];

    s3 [
        label="AWS S3 + IAM\\nCloud Object Storage",
        fillcolor="#FEF3C7"
    ];

    raw [
        label="Snowflake RAW\\nSource Tables",
        fillcolor="#DBEAFE"
    ];

    staging [
        label="dbt STAGING\\nCleaning and Standardization",
        fillcolor="#DBEAFE"
    ];

    marts [
        label="Snowflake MARTS\\nDimensions, Facts and Analytics",
        fillcolor="#DBEAFE"
    ];

    airflow [
        label="Apache Airflow\\nLocal Orchestration",
        fillcolor="#EDE9FE"
    ];

    nlp [
        label="Python NLP Pipeline\\nTransformer Sentiment + Topics",
        fillcolor="#DCFCE7"
    ];

    enriched [
        label="Snowflake AI Schema\\nEnriched Review Records",
        fillcolor="#DCFCE7"
    ];

    powerbi [
        label="Microsoft Power BI\\nDAX and Executive Reporting",
        fillcolor="#FEF3C7"
    ];

    export [
        label="Sanitized Aggregate Export",
        fillcolor="#F1F5F9"
    ];

    duckdb [
        label="DuckDB\\nPortable Analytics Warehouse",
        fillcolor="#FEF3C7"
    ];

    rag [
        label="RAG Assistant\\nGemini Embeddings + NumPy",
        fillcolor="#EDE9FE"
    ];

    sql [
        label="Natural Language to SQL\\nGemini + SQLGlot",
        fillcolor="#EDE9FE"
    ];

    app [
        label="Streamlit Application\\nAnalytics and AI Interfaces",
        fillcolor="#0F172A",
        fontcolor="#FFFFFF"
    ];

    source -> s3;
    s3 -> raw;
    raw -> staging;
    staging -> marts;

    source -> nlp;
    nlp -> enriched;
    enriched -> marts;

    airflow -> raw [style=dashed];
    airflow -> staging [style=dashed];
    airflow -> marts [style=dashed];

    marts -> powerbi;
    marts -> export;
    export -> duckdb;

    duckdb -> rag;
    duckdb -> sql;
    duckdb -> app;

    rag -> app;
    sql -> app;

    powerbi -> app [
        style=dashed,
        label=" Static previews",
        fontsize=9
    ];
}
""", use_container_width=True)

st.caption(
    "Dashed connections represent orchestration "
    "or static report presentation. "
    "The large-scale local NLP enrichment is a "
    "separate batch workflow."
)


# ----------------------------------------
# Architecture layers
# ----------------------------------------

st.divider()

st.subheader("Architecture Layers")

layers = [
    (
        "01 — Data Ingestion",
        "AWS S3, IAM, Python",
        "Store and ingest structured source datasets "
        "into the Snowflake warehouse."
    ),
    (
        "02 — Cloud Data Warehouse",
        "Snowflake",
        "Maintain RAW, STAGING, MARTS and AI schemas "
        "for analytical processing."
    ),
    (
        "03 — Transformation and Orchestration",
        "dbt, SQL, Apache Airflow",
        "Standardize source data, build dimensions "
        "and facts, and orchestrate local batch workflows."
    ),
    (
        "04 — AI Review Enrichment",
        "Python, Transformers, Keyword Classification",
        "Process customer review records using local "
        "sentiment inference and topic classification."
    ),
    (
        "05 — Business Intelligence",
        "Power BI, DAX, Power Query",
        "Build executive dashboards and business "
        "performance reporting."
    ),
    (
        "06 — Portable Analytics",
        "DuckDB",
        "Serve approved aggregate data without "
        "requiring an active Snowflake connection."
    ),
    (
        "07 — Generative AI",
        "Gemini, NumPy, SQLGlot",
        "Retrieve grounded business evidence and "
        "generate validated analytical SQL."
    ),
    (
        "08 — Application Delivery",
        "Streamlit, Plotly",
        "Provide a unified analytics and AI "
        "interface for public demonstration."
    )
]

for title, technologies, description in layers:

    with st.container(border=True):

        st.markdown(f"**{title}**")

        st.caption(technologies)

        st.write(description)


# ----------------------------------------
# Hybrid deployment strategy
# ----------------------------------------

st.divider()

st.subheader("Hybrid Deployment Strategy")

col1, col2 = st.columns(2)

with col1:

    with st.container(border=True):

        st.markdown("### Engineering Environment")

        st.markdown("""
        - AWS S3 and Snowflake
        - dbt transformations
        - Local Airflow orchestration
        - Local NLP enrichment
        - Power BI Desktop
        """)

with col2:

    with st.container(border=True):

        st.markdown("### Public Demo Environment")

        st.markdown("""
        - Streamlit application
        - Portable DuckDB database
        - Approved aggregate datasets
        - Power BI report previews
        - Gemini API integration
        """)

st.info(
    "The public demonstration is designed to remain "
    "independent of the Snowflake trial. "
    "AI features still require Gemini API access "
    "and available provider quota."
)


# ----------------------------------------
# Security architecture
# ----------------------------------------

st.subheader("Security and Data Governance")

st.markdown("""
- Warehouse credentials remain outside the public repository.
- Public analytics use selected aggregate data.
- Raw customer records and credentials are excluded.
- Text-to-SQL uses approved tables and columns.
- Generated SQL is validated before read-only execution.
- External database file and network access is disabled
  for the generated SQL connection.
- Original Power BI report files remain private.
""")

st.caption(
    "This architecture is designed for a portfolio "
    "demonstration rather than a production SLA."
)
