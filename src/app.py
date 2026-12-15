
import sys
import hashlib
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.backend import (  # pyrefly: ignore
    run_medical_report,
    prepare_rag_chunks,
    run_medical_rag,
    OUTPUT_PDF
)

st.set_page_config(
    page_title="Medical Simplified",
    page_icon="🩺",
    layout="wide"
)

st.title("Medical Simplified")
st.write("Upload your medical report to generate a simplified version and ask questions.")

# Initialize session state
if "collection" not in st.session_state:
    st.session_state.collection = None

if "embed_model" not in st.session_state:
    st.session_state.embed_model = None

if "processed_file_hash" not in st.session_state:
    st.session_state.processed_file_hash = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader(
    "Upload your medical report",
    type=["pdf"]
)

if uploaded_file:
    st.success(f"Uploaded: {uploaded_file.name}")

    pdf_bytes = uploaded_file.getvalue()
    current_file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if st.button("Generate Simplified Report"):

        with st.spinner("Processing your medical report..."):

            run_medical_report(pdf_bytes)

            # Prepare RAG only once after report generation
            collection, embed_model = prepare_rag_chunks(
                str(OUTPUT_PDF)
            )

            st.session_state.collection = collection
            st.session_state.embed_model = embed_model
            st.session_state.processed_file_hash = current_file_hash
            st.session_state.chat_history = []

        st.success("Simplified report generated successfully!")

    # Show download button for the processed report
    if (
        st.session_state.processed_file_hash == current_file_hash
        and OUTPUT_PDF.exists()
    ):
        st.download_button(
            label="Download Simplified Report",
            data=OUTPUT_PDF.read_bytes(),
            file_name="medical_report.pdf",
            mime="application/pdf"
        )

        # Medical Report Chatbot — always visible
st.divider()
st.subheader("💬 Medical Report Chatbot")

st.write("Ask questions after uploading your medical report PDF.")

if st.session_state.collection is None:

    st.info(
        "📄 Upload your medical report PDF and generate "
        "the simplified report to start asking questions."
    )

else:

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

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
                answer = run_medical_rag(
                    st.session_state.collection,
                    st.session_state.embed_model,
                    query_text
                )
                st.markdown(answer)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })
        
        