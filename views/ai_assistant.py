
import time
import streamlit as st

from services.rag_service import (
    load_or_build_index,
    ask_question,
    get_ai_error_message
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
        AI Business Assistant
    </h1>

    <p style="
        color: #CBD5E1;
        margin: 0;
        font-size: 15px;
    ">
        Ask business questions and discover
        insights grounded in your analytics warehouse.
    </p>
</div>
""")


# ----------------------------------------
# Session state
# ----------------------------------------

if "rag_messages" not in st.session_state:
    st.session_state.rag_messages = []

if "rag_request_count" not in st.session_state:
    st.session_state.rag_request_count = 0

if "rag_last_request" not in st.session_state:
    st.session_state.rag_last_request = 0.0


@st.cache_resource(show_spinner=False)
def initialize_rag():
    return load_or_build_index()


# ----------------------------------------
# Sidebar configuration
# ----------------------------------------

with st.sidebar:

    st.divider()

    st.subheader("AI Assistant Settings")

    top_k = st.slider(
        "Retrieved evidence documents",
        min_value=3,
        max_value=8,
        value=5
    )

    st.caption(
        "Higher values provide more context "
        "but increase API consumption."
    )

    st.caption(
        f"Requests used: "
        f"{st.session_state.rag_request_count}/20"
    )

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):
        st.session_state.rag_messages = []
        st.rerun()


# ----------------------------------------
# Initialize knowledge base
# ----------------------------------------

try:

    with st.spinner(
        "Preparing the business knowledge base..."
    ):

        documents, vectors = initialize_rag()

except Exception as error:

    st.error(get_ai_error_message(error))

    st.stop()


# ----------------------------------------
# Knowledge base metrics
# ----------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Knowledge Documents",
    len(documents)
)

col2.metric(
    "Vector Dimensions",
    vectors.shape[1]
)

col3.metric(
    "Knowledge Base",
    "Ready"
)

st.divider()


# ----------------------------------------
# Evidence display
# ----------------------------------------

def show_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Retrieved evidence ({len(sources)} documents)"
    ):

        for source in sources:

            st.markdown(
                f"**[{source['id']}] "
                f"{source['title']}**"
            )

            st.caption(source["source"])

            st.write(source["content"])

            st.caption(
                f"Cosine similarity: "
                f"{source['similarity']:.3f}"
            )

            st.divider()


# ----------------------------------------
# Suggested questions
# ----------------------------------------

selected_question = None

if not st.session_state.rag_messages:

    st.subheader("Explore your business data")

    st.caption(
        "Select a suggested question "
        "or ask your own below."
    )

    suggestions = [
        "What is the overall business performance?",
        "Which cities generate the highest revenue?",
        "What are the most common customer complaints?",
        "Summarize customer sentiment across all reviews.",
        "Which cuisines generate the most revenue?",
        "What is the overall delivery success rate?"
    ]

    columns = st.columns(2)

    for index, question in enumerate(suggestions):

        with columns[index % 2]:

            if st.button(
                question,
                key=f"rag_suggestion_{index}",
                use_container_width=True
            ):
                selected_question = question


# ----------------------------------------
# Display conversation
# ----------------------------------------

for message in st.session_state.rag_messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            show_sources(
                message.get("sources", [])
            )


# ----------------------------------------
# Chat input
# ----------------------------------------

typed_question = st.chat_input(
    "Ask anything about your business analytics...",
    max_chars=1000
)

question = selected_question or typed_question


# ----------------------------------------
# Generate answer
# ----------------------------------------

if question:

    if st.session_state.rag_request_count >= 20:

        st.warning(
            "This session has reached its AI request limit."
        )

        st.stop()

    if (
        time.monotonic()
        - st.session_state.rag_last_request
        < 3
    ):

        st.warning(
            "Please wait a few seconds before asking again."
        )

        st.stop()

    history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.rag_messages
    ]

    st.session_state.rag_messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.rag_request_count += 1
    st.session_state.rag_last_request = time.monotonic()

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Retrieving evidence and generating insights..."
            ):

                result = ask_question(
                    question=question,
                    documents=documents,
                    vectors=vectors,
                    history=history,
                    top_k=top_k
                )

            st.markdown(result["answer"])

            show_sources(result["sources"])

            st.session_state.rag_messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            })

        except Exception as error:

            error_message = get_ai_error_message(error)

            st.error(error_message)

            st.session_state.rag_messages.append({
                "role": "assistant",
                "content": error_message,
                "sources": []
            })


st.divider()

st.caption(
    "Powered by Gemini, semantic vector retrieval "
    "and DuckDB. Answers are based on retrieved "
    "aggregate business evidence and may be incomplete."
)
