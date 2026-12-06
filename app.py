
import streamlit as st
from pathlib import Path
from io import BytesIO

from document_loader import load_uploaded_pdf
from text_chunker import create_chunks
from retriever import build_retriever, search_chunks
from llm import generate_answer


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Neural RAG AI",
    page_icon="🤖",
    layout="wide"
)


# ---------------- DARK THEME ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d18, #101827);
    color: #e5e7eb;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 950px;
    padding-top: 2rem;
}

h1, h2, h3, p, label {
    color: #e5e7eb;
}

[data-testid="stChatMessage"] {
    background-color: #172235;
    border: 1px solid #29364d;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stSidebar"] {
    background-color: #0b1220;
}

.stButton button {
    background-color: #263b5b;
    color: white;
    border-radius: 10px;
    border: 1px solid #52617a;
}
</style>
""", unsafe_allow_html=True)


# ---------------- BUILD DOCUMENT INDEX ----------------

@st.cache_resource
def initialize_chatbot(document_data):

    all_chunks = []
    chunk_sources = []

    for filename, pdf_bytes in document_data:

        pdf_file = BytesIO(pdf_bytes)

        text = load_uploaded_pdf(pdf_file)

        if not text.strip():
            continue

        chunks = create_chunks(text)

        all_chunks.extend(chunks)

        chunk_sources.extend([filename] * len(chunks))

    if not all_chunks:
        raise ValueError("No readable text found in the uploaded PDFs.")

    bm25, tokenized_chunks = build_retriever(all_chunks)

    return all_chunks, chunk_sources, bm25


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🤖 Neural RAG AI")

    st.markdown("---")

    st.subheader("📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.caption("You can upload multiple PDF documents.")

    st.markdown("---")

    st.subheader("About")

    st.write(
        "An AI assistant that answers questions "
        "from your PDF documents."
    )

    st.write("🧠 AI Model: Gemini")
    st.write("🔎 Retrieval: BM25")

    st.markdown("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------- COLLECT PDF DOCUMENTS ----------------

default_pdf = Path("documents/notes.pdf")

if not default_pdf.exists():
    st.error("Default PDF documents/notes.pdf was not found.")
    st.stop()

document_data = [
    ("notes.pdf", default_pdf.read_bytes())
]

if uploaded_files:

    for uploaded_file in uploaded_files:

        document_data.append(
            (uploaded_file.name, uploaded_file.getvalue())
        )


# ---------------- INITIALIZE CHATBOT ----------------

try:

    with st.spinner("Processing your PDF documents..."):

        chunks, chunk_sources, bm25 = initialize_chatbot(
            tuple(document_data)
        )

except Exception as e:

    st.error(f"Document processing failed: {e}")
    st.stop()


# ---------------- MAIN INTERFACE ----------------

st.title("✨ Neural RAG AI")

st.caption("Your intelligent multi-document AI assistant")

st.markdown("---")

st.success(
    f"Knowledge base ready! {len(document_data)} PDF(s) "
    f"and {len(chunks)} text chunks loaded."
)


# ---------------- CHAT HISTORY ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ---------------- USER QUESTION ----------------

question = st.chat_input("Ask something about your PDFs...")


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                results = search_chunks(
                    question,
                    chunks,
                    bm25,
                    top_k=3
                )

                if not results:

                    answer = (
                        "I couldn't find relevant information "
                        "in your uploaded documents."
                    )

                    sources = []

                else:

                    context_parts = []
                    sources = []

                    for result in results:

                        chunk_index = result["chunk_number"] - 1

                        filename = chunk_sources[chunk_index]

                        context_parts.append(
                            f"Source document: {filename}\n"
                            f"{result['chunk']}"
                        )

                        sources.append(filename)

                    context = "\n\n".join(context_parts)

                    answer = generate_answer(question, context)

                st.markdown(answer)

                if sources:

                    unique_sources = list(dict.fromkeys(sources))

                    with st.expander("📚 View source documents"):

                        for source in unique_sources:
                            st.write(f"📄 {source}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")
