
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file")

client = genai.Client(api_key=api_key)


def generate_answer(question, context):

    prompt = f"""
    You are an intelligent PDF-based AI assistant.

    Answer the user's question using only the
    information provided in the context.

    Instructions:
    1. Give clear and understandable answers.
    2. Do not invent facts.
    3. If the answer is not available in the
       context, say so.
    4. Use bullet points when appropriate.

    CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


if __name__ == "__main__":

    answer = generate_answer(
        "What is the estimated budget?",
        "The estimated budget for IGNITE 2K26 is ₹1,00,000."
    )

    print("\nChatbot Answer:\n")
    print(answer)
