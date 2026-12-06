from llm import generate_answer
import re
from rank_bm25 import BM25Okapi

from document_loader import load_pdf
from text_chunker import create_chunks


def tokenize(text):

    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    return words


def build_retriever(chunks):

    tokenized_chunks = [tokenize(chunk) for chunk in chunks]

    bm25 = BM25Okapi(tokenized_chunks)

    return bm25, tokenized_chunks


def search_chunks(query, chunks, bm25, top_k=3):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_k]:

        if scores[index] > 0:

            results.append({
                "chunk": chunks[index],
                "score": scores[index],
                "chunk_number": index + 1
            })

    return results


if __name__ == "__main__":
    print("Loading PDF...")

    text = load_pdf("documents/notes.pdf")
    chunks = create_chunks(text)

    print("Total chunks:", len(chunks))

    bm25, tokenized_chunks = build_retriever(chunks)

    print("\n🤖 RAG Chatbot is Ready!")
    print("Ask questions about your PDF.")
    print("Type 'exit' to stop.")

    while True:
        query = input("\nYou: ")

        if query.lower() == "exit":
            print("Chatbot closed.")
            break

        results = search_chunks(query, chunks, bm25)

        if not results:
            print("\nBot: No relevant information found in the PDF.")
            continue

        context = "\n\n".join(
            result["chunk"] for result in results
        )

        answer = generate_answer(query, context)

        print("\nBot:", answer)