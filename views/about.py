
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
        INSIGHTFLOW AI / PROJECT INFORMATION
    </div>

    <h1 style="
        color: white;
        margin: 10px 0;
        font-size: 32px;
    ">
        About InsightFlow AI
    </h1>

    <p style="
        color: #CBD5E1;
        margin: 0;
        font-size: 15px;
    ">
        Gen-AI Powered Cloud Data Engineering
        and Analytics Platform.
    </p>
</div>
""")


# ----------------------------------------
# Project overview
# ----------------------------------------

st.subheader("Project Overview")

st.write(
    "InsightFlow AI is an end-to-end data engineering "
    "and generative AI portfolio project that transforms "
    "large-scale food delivery datasets into actionable "
    "business intelligence."
)

st.write(
    "The platform combines cloud data warehousing, "
    "automated transformations, local NLP enrichment, "
    "interactive dashboards and AI-powered analytical "
    "interfaces in a unified application."
)


# ----------------------------------------
# Project scale
# ----------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("Order Records", "10M")
col2.metric("Source Reviews", "300K")
col3.metric("Enriched Reviews", "200K+")
col4.metric("RAG Documents", "126")

st.caption(
    "Project scale reflects the verified "
    "development dataset snapshot."
)


# ----------------------------------------
# Technical capabilities
# ----------------------------------------

st.divider()

st.subheader("Technical Capabilities")

capabilities = [
    (
        "Cloud Data Engineering",
        "AWS S3 ingestion, Snowflake warehousing "
        "and structured analytical schemas."
    ),
    (
        "Data Transformation",
        "dbt staging models, fact tables, "
        "dimensions and business data marts."
    ),
    (
        "Business Intelligence",
        "Power BI reporting, DAX measures "
        "and interactive Streamlit dashboards."
    ),
    (
        "Large-Scale NLP",
        "Local transformer-based sentiment analysis "
        "and rule-based topic classification."
    ),
    (
        "Retrieval-Augmented Generation",
        "Gemini embeddings, cached vector retrieval "
        "and evidence-grounded business answers."
    ),
    (
        "Natural Language to SQL",
        "Gemini-generated SQL with AST validation "
        "and restricted DuckDB execution."
    )
]

columns = st.columns(2)

for index, (title, description) in enumerate(capabilities):

    with columns[index % 2]:

        with st.container(border=True):

            st.markdown(f"**{title}**")

            st.write(description)


# ----------------------------------------
# Technology stack
# ----------------------------------------

st.divider()

st.subheader("Technology Stack")

st.dataframe(
    [
        {
            "Layer": "Cloud Storage",
            "Technologies": "AWS S3, IAM"
        },
        {
            "Layer": "Data Warehouse",
            "Technologies": "Snowflake"
        },
        {
            "Layer": "Data Transformation",
            "Technologies": "dbt, SQL"
        },
        {
            "Layer": "Orchestration",
            "Technologies": "Apache Airflow"
        },
        {
            "Layer": "Programming",
            "Technologies": "Python"
        },
        {
            "Layer": "Business Intelligence",
            "Technologies": "Power BI, DAX, Power Query"
        },
        {
            "Layer": "Portable Analytics",
            "Technologies": "DuckDB, Pandas"
        },
        {
            "Layer": "NLP",
            "Technologies": "PyTorch, Transformers"
        },
        {
            "Layer": "Generative AI",
            "Technologies": "Gemini API, NumPy, SQLGlot"
        },
        {
            "Layer": "Application",
            "Technologies": "Streamlit, Plotly"
        }
    ],
    hide_index=True,
    use_container_width=True
)


# ----------------------------------------
# NLP methodology
# ----------------------------------------

st.divider()

st.subheader("AI Review Enrichment Methodology")

st.markdown("""
The local enrichment pipeline processed **200,000
review records**, containing **294 distinct review texts**.

Sentiment classification uses a multilingual
transformer model, while topic classification
uses keyword-based rules.

Repeated review texts are cached to reduce
redundant processing.
""")

col1, col2 = st.columns(2)

col1.metric(
    "Sample Sentiment Accuracy",
    "95.45%"
)

col2.metric(
    "Sample Topic Relevance",
    "100%"
)

st.caption(
    "These figures come from a small manual assessment "
    "of 22 samples. Topic relevance is not strict "
    "single-label classification accuracy. "
    "The results do not establish population-level "
    "model performance."
)


# ----------------------------------------
# Project limitations
# ----------------------------------------

st.divider()

st.subheader("Project Scope and Limitations")

st.markdown("""
- This is an independent educational portfolio project,
  not an official Zomato product.
- Analytics represent a prepared dataset snapshot,
  not live commercial business operations.
- The review dataset contains repeated text patterns.
- AI responses may be incomplete or incorrect.
- Text-to-SQL supports restricted single-table analytics.
- Power BI reports are presented as static previews.
- The public demo uses portable aggregate data
  instead of a live Snowflake connection.
- AI availability depends on Gemini API quotas.
""")


# ----------------------------------------
# Developer information
# ----------------------------------------

st.divider()

st.subheader("Developed By")

with st.container(border=True):

    st.markdown("### Shubham Tyagi")

    st.caption(
        "BCA (Specialized in Data Science) | 2021–2024"
    )

    st.write(
        "Interested in data engineering, "
        "data engineering and applied generative AI."
    )

    st.link_button(
        "View Project on GitHub",
        "https://github.com/ShubhTyagi1616/"
        "InsightFlow-AI---Gen-AI-Powered-Cloud-"
        "Data-Engineering-Analytics-Platform"
    )


st.divider()

st.caption(
    "InsightFlow AI | Data Engineering, "
    "Business Intelligence and Generative AI"
)
