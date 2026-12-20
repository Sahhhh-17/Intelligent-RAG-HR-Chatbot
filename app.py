import streamlit as st
import os
import re
import numpy as np
from pypdf import PdfReader
from google import genai

st.set_page_config(
    page_title="Intelligent RAG HR Chatbot",
    page_icon="🤖"
)

st.title("🤖 Intelligent RAG HR Assistant")
st.write("Ask questions about company HR policies.")

# Gemini API connection
client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)

# Read HR PDF documents
@st.cache_data
def load_documents():
    documents = []
    folder = "hr_documents"

    if not os.path.exists(folder):
        raise FileNotFoundError("hr_documents folder not found.")

    for filename in os.listdir(folder):
        if filename.lower().endswith(".pdf"):
            reader = PdfReader(os.path.join(folder, filename))

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""

                if text.strip():
                    documents.append({
                        "text": text,
                        "source": filename,
                        "page": page_number
                    })

    if not documents:
        raise ValueError("No readable PDF documents found.")

    return documents


documents = load_documents()

# Split documents into chunks
def create_chunks():
    chunks = []

    for doc in documents:
        text = doc["text"]

        for i in range(0, len(text), 800):
            part = text[i:i + 800]

            if part.strip():
                chunks.append({
                    "text": part,
                    "source": doc["source"],
                    "page": doc["page"]
                })

    return chunks


chunks = create_chunks()


# Simple keyword-based retrieval
def retrieve_context(question):
    question_words = set(
        re.findall(r"[a-zA-Z0-9]+", question.lower())
    )

    stop_words = {
        "the", "is", "are", "a", "an", "of", "to",
        "in", "for", "what", "how", "when", "does",
        "do", "can", "i", "we", "you", "and", "on"
    }

    question_words -= stop_words

    scored_chunks = []

    for chunk in chunks:
        text_words = set(
            re.findall(r"[a-zA-Z0-9]+", chunk["text"].lower())
        )

        score = len(question_words.intersection(text_words))

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        chunk for score, chunk in scored_chunks[:5]
    ]


# Generate answer using Gemini
def ask_bot(question):
    results = retrieve_context(question)

    if not results:
        return (
            "This information is not available in the "
            "provided HR documents.",
            []
        )

    context = ""

    for item in results:
        context += (
            f"\nSource: {item['source']}, "
            f"Page: {item['page']}\n"
            f"{item['text']}\n"
        )

    prompt = f"""
You are an HR policy assistant.

Answer using ONLY the supplied HR document context.

Do not invent facts.
If the answer is not present in the context,
say that the information is not available
in the provided HR documents.

Include the PDF filename and page number
supporting the answer.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text, results


# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input(
    "Type your HR question here..."
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching HR documents..."):
            try:
                answer, sources = ask_bot(question)

                st.markdown(answer)

                if sources:
                    st.subheader("📄 Retrieved PDF Sources")

                    for source in sources:
                        with st.expander(
                            f"{source['source']} — Page {source['page']}"
                        ):
                            st.write(source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Error: {e}")