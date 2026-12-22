
import time
import logging

import streamlit as st
import pandas as pd
import plotly.express as px

from services.rag_service import get_ai_error_message
from services.text_to_sql_service import (
    ask_database,
    ALLOWED_SCHEMA
)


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
        INSIGHTFLOW AI / GENERATIVE INTELLIGENCE
    </div>

    <h1 style="
        color: white;
        margin: 10px 0;
        font-size: 32px;
    ">
        Natural Language to SQL
    </h1>

    <p style="
        color: #CBD5E1;
        margin: 0;
        font-size: 15px;
    ">
        Turn business questions into validated SQL
        queries and explore actual analytical results.
    </p>
</div>
""")


# ----------------------------------------
# Session state
# ----------------------------------------

if "sql_question" not in st.session_state:
    st.session_state.sql_question = ""

if "sql_result" not in st.session_state:
    st.session_state.sql_result = None

if "sql_request_count" not in st.session_state:
    st.session_state.sql_request_count = 0

if "sql_last_request" not in st.session_state:
    st.session_state.sql_last_request = 0.0


# ----------------------------------------
# Overview metrics
# ----------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Approved Data Marts",
    len(ALLOWED_SCHEMA)
)

col2.metric(
    "Execution Mode",
    "Read-only"
)

col3.metric(
    "Maximum Result Rows",
    "500"
)

st.divider()


# ----------------------------------------
# Sidebar
# ----------------------------------------

with st.sidebar:

    st.divider()

    st.subheader("SQL Assistant Settings")

    st.caption(
        f"Requests used: "
        f"{st.session_state.sql_request_count}/20"
    )

    if st.button(
        "Clear SQL results",
        use_container_width=True
    ):

        st.session_state.sql_question = ""
        st.session_state.sql_result = None

        st.rerun()

    with st.expander("Available data schema"):

        for table, columns in ALLOWED_SCHEMA.items():

            st.markdown(f"**marts.{table}**")

            st.code(
                "\n".join(columns),
                language="text"
            )


# ----------------------------------------
# Suggested business questions
# ----------------------------------------

st.subheader("Explore business questions")

suggestions = [
    "Show the top 10 cities by total revenue.",
    "What is the total GMV and total orders?",
    "Show monthly revenue trends.",
    "Show review counts by sentiment.",
    "Which topics have the most negative reviews?",
    "Show the top 10 cuisines by revenue."
]


def select_question(question):

    st.session_state.sql_question = question

    st.session_state.sql_result = None


columns = st.columns(2)

for index, question in enumerate(suggestions):

    with columns[index % 2]:

        st.button(
            question,
            key=f"sql_suggestion_{index}",
            use_container_width=True,
            on_click=select_question,
            args=(question,)
        )


# ----------------------------------------
# Natural language input
# ----------------------------------------

with st.form("natural_language_sql_form"):

    question = st.text_area(
        "Enter your business question",
        key="sql_question",
        placeholder=(
            "Example: Which five cities have "
            "the highest delivery success rate?"
        ),
        height=100,
        max_chars=1000
    )

    submitted = st.form_submit_button(
        "Generate and Execute SQL",
        type="primary",
        use_container_width=True
    )


# ----------------------------------------
# Generate and execute query
# ----------------------------------------

if submitted:

    st.session_state.sql_result = None

    if not question.strip():

        st.warning("Please enter a business question.")

    elif st.session_state.sql_request_count >= 20:

        st.warning(
            "This session has reached its AI request limit."
        )

    elif (
        time.monotonic()
        - st.session_state.sql_last_request
        < 3
    ):

        st.warning(
            "Please wait a few seconds before trying again."
        )

    else:

        st.session_state.sql_request_count += 1

        st.session_state.sql_last_request = (
            time.monotonic()
        )

        try:

            started = time.perf_counter()

            with st.spinner(
                "Generating, validating and executing SQL..."
            ):

                result = ask_database(question)

            result["elapsed"] = (
                time.perf_counter() - started
            )

            result["question"] = question

            st.session_state.sql_result = result

        except ValueError:
            logging.exception("Text-to-SQL response or validation failed")
            st.error(
                "The generated response was invalid or failed SQL validation. "
                "Try a simpler business question."
            )

        except Exception as error:
            # Detailed trace is visible only to the application owner in Cloud logs.
            logging.exception("Text-to-SQL request failed")
            st.error(get_ai_error_message(error))


# ----------------------------------------
# Display query results
# ----------------------------------------

result = st.session_state.sql_result

if result:

    if not result["supported"]:

        st.warning(
            "This question is not supported "
            "by the available analytical schema."
        )

        st.write(result["reason"])

    else:

        df = result["data"]

        st.success(
            "SQL validation and execution completed."
        )

        st.caption(
            f"Question: {result['question']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Returned Rows",
            f"{len(df):,}"
        )

        col2.metric(
            "Result Columns",
            len(df.columns)
        )

        col3.metric(
            "Total Response Time",
            f"{result['elapsed']:.2f}s"
        )

        st.subheader("Generated SQL")

        st.code(
            result["sql"],
            language="sql"
        )

        st.subheader("Query Results")

        if df.empty:

            st.info(
                "The query returned no matching records."
            )

        else:

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------
            # Automatic visualization
            # --------------------------------

            numeric_columns = (
                df.select_dtypes(
                    include="number"
                ).columns.tolist()
            )

            dimension_columns = [
                column
                for column in df.columns
                if column not in numeric_columns
            ]

            if (
                len(df) > 1
                and numeric_columns
                and dimension_columns
            ):

                st.subheader("Result Visualization")

                x_column = st.selectbox(
                    "Dimension",
                    dimension_columns,
                    key="sql_chart_dimension"
                )

                y_column = st.selectbox(
                    "Metric",
                    numeric_columns,
                    key="sql_chart_metric"
                )

                chart_type = st.radio(
                    "Chart type",
                    ["Bar", "Line"],
                    horizontal=True
                )

                chart_data = df.head(50)

                if chart_type == "Line":

                    fig = px.line(
                        chart_data,
                        x=x_column,
                        y=y_column,
                        markers=True
                    )

                else:

                    fig = px.bar(
                        chart_data,
                        x=x_column,
                        y=y_column,
                        color_discrete_sequence=[
                            "#2563EB"
                        ]
                    )

                fig.update_layout(
                    template="plotly_white",
                    height=400,
                    margin=dict(
                        l=20,
                        r=20,
                        t=20,
                        b=20
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Visualization displays up to "
                    "the first 50 returned rows."
                )

            # --------------------------------
            # Export results
            # --------------------------------

            # Protect text cells from spreadsheet
            # formula interpretation during export.

            export_df = df.copy()

            def safe_csv_value(value):

                if (
                    isinstance(value, str)
                    and value.lstrip().startswith(
                        ("=", "+", "-", "@")
                    )
                ):

                    return "'" + value

                return value

            for column in export_df.columns:

                if not pd.api.types.is_numeric_dtype(
                    export_df[column]
                ):

                    export_df[column] = (
                        export_df[column].map(
                            safe_csv_value
                        )
                    )

            st.download_button(
                "Download Results as CSV",
                data=export_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="insightflow_sql_results.csv",
                mime="text/csv",
                use_container_width=True
            )

            if len(df) == 500:

                st.caption(
                    "The result reached the 500-row limit."
                )


st.divider()

st.caption(
    "Powered by Gemini, SQLGlot and DuckDB. "
    "Only validated, read-only queries against "
    "approved analytical tables are supported."
)
