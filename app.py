
import streamlit as st

from views.home import render_home
from services.database import check_connection


# -----------------------------------------
# GLOBAL APPLICATION CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="InsightFlow AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -----------------------------------------
# PAGE DEFINITIONS
# -----------------------------------------

home_page = st.Page(
    render_home,
    title="Home",
    icon=":material/home:",
    default=True
)

analytics_page = st.Page(
    "views/business_analytics.py",
    title="Business Analytics",
    icon=":material/analytics:",
    url_path="business-analytics"
)

powerbi_page = st.Page(
    "views/powerbi_dashboard.py",
    title="Power BI Dashboard",
    icon=":material/dashboard:",
    url_path="power-bi"
)

review_page = st.Page(
    "views/review_intelligence.py",
    title="AI Review Intelligence",
    icon=":material/psychology:",
    url_path="review-intelligence"
)

assistant_page = st.Page(
    "views/ai_assistant.py",
    title="AI Chat Assistant",
    icon=":material/chat:",
    url_path="ai-assistant"
)

sql_page = st.Page(
    "views/text_to_sql.py",
    title="Natural Language to SQL",
    icon=":material/database:",
    url_path="text-to-sql"
)

architecture_page = st.Page(
    "views/architecture.py",
    title="Data Pipeline Architecture",
    icon=":material/account_tree:",
    url_path="architecture"
)

about_page = st.Page(
    "views/about.py",
    title="About",
    icon=":material/info:",
    url_path="about"
)


# -----------------------------------------
# CENTRALIZED NAVIGATION
# -----------------------------------------

navigation = st.navigation(
    {
        "Overview": [
            home_page
        ],
        "Business Intelligence": [
            analytics_page,
            powerbi_page,
            review_page
        ],
        "Generative AI": [
            assistant_page,
            sql_page
        ],
        "Project Information": [
            architecture_page,
            about_page
        ]
    },
    position="sidebar",
    expanded=True
)


# -----------------------------------------
# GLOBAL SIDEBAR BRANDING
# -----------------------------------------

with st.sidebar:

    st.divider()

    st.markdown("### InsightFlow AI")

    st.caption(
        "Gen-AI Powered Cloud Data Engineering "
        "& Analytics Platform"
    )

    try:
        if check_connection():
            st.success("DuckDB Connected")
        else:
            st.warning("Database Unavailable")

    except Exception:
        st.warning("Database Unavailable")

    st.caption(
        "Analytics Mode: Portable Snapshot"
    )

    st.caption("Version 1.0")


# -----------------------------------------
# RUN SELECTED PAGE
# -----------------------------------------

navigation.run()
