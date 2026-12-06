
import streamlit as st

from document_loader import load_pdf
from text_chunker import create_chunks
from retriever import build_retriever, search_chunks
from llm import generate_answer


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Neural RAG AI",
    page_icon="🤖",
    layout="wide"
)


# ---------------- DARK THEME CSS ----------------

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

[data-testid="stChatInput"] {
    border: 1px solid #52617a;
    border-radius: 14px;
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

.stButton button:hover {
    background-color: #365987;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD PDF AND RETRIEVER ----------------

@st.cache_resource
def initialize_chatbot():

    text = load_pdf("documents/notes.pdf")

    chunks = create_chunks(text)

    bm25, tokenized_chunks = build_retriever(chunks)

    return chunks, bm25


with st.spinner("Initializing your AI assistant..."):
    chunks, bm25 = initialize_chatbot()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🤖 Neural RAG AI")

    st.markdown("---")

    st.subheader("About")

    st.write(
        "An AI assistant that answers questions "
        "from your uploaded PDF documents."
    )

    st.markdown("---")

    st.write("🧠 AI Model: Gemini")

    st.write("🔎 Retrieval: BM25")

    st.write(f"📄 Total Chunks: {len(chunks)}")

    st.markdown("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------- MAIN CHAT INTERFACE ----------------

st.title("✨ Neural RAG AI")

st.caption("Your intelligent PDF-powered assistant")

st.markdown("---")


# Initialize chat history

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- USER INPUT ----------------

question = st.chat_input("Ask something about your PDF...")


if question:

    # Display user message

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    # Retrieve relevant information and generate answer

    with st.chat_message("assistant"):

        with st.spinner("Searching your document and generating answer..."):

            try:

                results = search_chunks(
                    question,
                    chunks,
                    bm25,
                    top_k=3
                )

                if not results:

                    answer = "I couldn't find relevant information in your PDF."

                else:

                    context = "\n\n".join(
                        result["chunk"] for result in results
                    )

                    answer = generate_answer(question, context)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")
