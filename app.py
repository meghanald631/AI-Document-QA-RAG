import streamlit as st
from dotenv import load_dotenv
import os

from rag_engine import (
    extract_pdf_pages,
    split_pages_into_chunks,
    embed_texts,
    retrieve_relevant_chunks,
    answer_question,
)

load_dotenv()

st.set_page_config(page_title="AI Document Q&A", page_icon="📄", layout="wide")

st.title("📄 AI Document Q&A")
st.caption("Upload a PDF and ask questions grounded in its content.")

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    st.warning("Add your Gemini API key to the .env file, then restart the app.")
    st.code("GEMINI_API_KEY=your_api_key_here")
    st.stop()

with st.sidebar:
    st.header("How it works")
    st.write("1. Upload a PDF.")
    st.write("2. The app extracts and splits the text.")
    st.write("3. Gemini embeddings help retrieve relevant passages.")
    st.write("4. Gemini answers using the retrieved passages.")
    st.divider()
    st.caption("Your PDF is processed in this app session. Do not upload confidential documents.")

uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None:
    file_signature = f"{uploaded_file.name}-{uploaded_file.size}"

    if st.session_state.get("file_signature") != file_signature:
        with st.spinner("Reading and indexing your PDF..."):
            try:
                pages = extract_pdf_pages(uploaded_file.getvalue())
                chunks = split_pages_into_chunks(pages)
                if not chunks:
                    st.error("No readable text was found. This app currently supports text-based PDFs, not scanned image-only PDFs.")
                    st.stop()

                vectors = embed_texts([chunk["text"] for chunk in chunks], api_key)
                st.session_state["pages"] = pages
                st.session_state["chunks"] = chunks
                st.session_state["vectors"] = vectors
                st.session_state["file_signature"] = file_signature
                st.session_state["chat_history"] = []
            except Exception as exc:
                st.error(f"Could not process the PDF: {exc}")
                st.stop()

    chunks = st.session_state["chunks"]
    vectors = st.session_state["vectors"]

    st.success(f"Document ready: {uploaded_file.name} · {len(chunks)} text chunks indexed")
    st.subheader("Ask a question")
    question = st.text_input(
        "Your question",
        placeholder="Example: What are the main findings of this document?",
        key="question_input",
    )

    if st.button("Get answer", type="primary", disabled=not question.strip()):
        with st.spinner("Finding relevant passages and generating an answer..."):
            try:
                relevant_chunks = retrieve_relevant_chunks(question, chunks, vectors, api_key, top_k=4)
                answer = answer_question(question, relevant_chunks, api_key)
                st.session_state["chat_history"].append(
                    {"question": question, "answer": answer, "sources": relevant_chunks}
                )
                
            except Exception as exc:
                st.error(f"Something went wrong while generating the answer: {exc}")

    for item in reversed(st.session_state.get("chat_history", [])):
        st.markdown("---")
        st.markdown(f"**You asked:** {item['question']}")
        st.markdown(f"**Answer:** {item['answer']}")
        with st.expander("View retrieved source passages"):
            for source in item["sources"]:
                st.markdown(f"**Page {source['page']}**")
                st.write(source["text"])

else:
    st.info("Upload a text-based PDF to begin.")
