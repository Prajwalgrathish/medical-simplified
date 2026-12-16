import os
import requests
import streamlit as st

API_BASE_URL = os.getenv(
    "BACKEND_API_URL",
    "http://localhost:8000"
).rstrip("/")

st.set_page_config(
    page_title="Medical Simplified",
    page_icon="??",
    layout="wide"
)

st.title("Medical Simplified")
st.write("Ask questions about a simplified medical report.")

# Initialize frontend session state
defaults = {
    "default_report_id": None,
    "active_report_id": None,
    "active_filename": None,
    "chat_history": [],
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def load_default_report():
    response = requests.get(
        f"{API_BASE_URL}/api/rag/default",
        timeout=(10, 60)
    )
    response.raise_for_status()
    return response.json()


# Load the default RAG document on the first visit
if st.session_state.default_report_id is None:
    try:
        with st.spinner("Connecting to the default medical report..."):
            default_data = load_default_report()

        st.session_state.default_report_id = default_data["report_id"]

        if st.session_state.active_report_id is None:
            st.session_state.active_report_id = default_data["report_id"]
            st.session_state.active_filename = default_data["filename"]

    except requests.RequestException:
        st.warning(
            "The default medical report is not ready. "
            "Check the backend and try again."
        )

        if st.button("Retry connection"):
            st.rerun()


st.divider()
st.subheader("?? Medical Report Chatbot")

# Upload an already-simplified PDF directly into RAG
st.write("Upload an already-simplified medical PDF to chat about your own report.")

uploaded_file = st.file_uploader(
    "Upload simplified medical report",
    type=["pdf"],
    key="rag_pdf_uploader"
)

if st.button(
    "Upload PDF and switch chatbot",
    disabled=uploaded_file is None
):
    try:
        with st.spinner("Preparing PDF for RAG..."):
            response = requests.post(
                f"{API_BASE_URL}/api/rag/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "application/pdf"
                    )
                },
                timeout=(15, 600)
            )

            response.raise_for_status()
            data = response.json()

        st.session_state.active_report_id = data["report_id"]
        st.session_state.active_filename = data["filename"]
        st.session_state.chat_history = []

        st.success("PDF indexed successfully. Chatbot switched to your report.")
        st.rerun()

    except requests.RequestException as exc:
        detail = (
            exc.response.text
            if exc.response is not None
            else str(exc)
        )
        st.error(f"PDF upload failed: {detail}")


# Show the current document
if st.session_state.active_report_id:
    st.success(
        f"Active document: {st.session_state.active_filename}"
    )

    if (
        st.session_state.default_report_id
        and st.session_state.active_report_id
        != st.session_state.default_report_id
    ):
        if st.button("Switch back to default report"):
            st.session_state.active_report_id = (
                st.session_state.default_report_id
            )
            st.session_state.active_filename = "default_simplified_report.pdf"
            st.session_state.chat_history = []
            st.rerun()

    # Display previous conversation
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat with the active PDF
    query_text = st.chat_input(
        "Ask a question about your medical report..."
    )

    if query_text:
        st.session_state.chat_history.append({
            "role": "user",
            "content": query_text
        })

        with st.chat_message("user"):
            st.markdown(query_text)

        with st.chat_message("assistant"):
            with st.spinner("Finding relevant information..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/api/chat",
                        json={
                            "report_id": st.session_state.active_report_id,
                            "query": query_text
                        },
                        timeout=(15, 180)
                    )
                    response.raise_for_status()

                    answer = response.json()["answer"]
                    st.markdown(answer)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except requests.RequestException as exc:
                    detail = (
                        exc.response.text
                        if exc.response is not None
                        else str(exc)
                    )
                    st.error(f"Chat request failed: {detail}")

else:
    st.info(
        "The default report is not available yet. "
        "Please retry the backend connection."
    )
