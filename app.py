import streamlit as st
import os
import re
from pypdf import PdfReader
from google import genai

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Intelligent RAG HR Assistant",
    page_icon="🤖",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef2ff, #f5f3ff, #eff6ff);
}

.main-title {
    background: linear-gradient(90deg, #4338ca, #7c3aed, #2563eb);
    padding: 25px;
    border-radius: 18px;
    color: white;
    text-align: center;
    margin-bottom: 20px;
}

.main-title h1 {
    color: white;
    font-size: 34px;
}

.main-title p {
    color: #e0e7ff;
    font-size: 16px;
}

.stChatMessage {
    background: white;
    border-radius: 15px;
    padding: 12px;
    border: 1px solid #ddd6fe;
}

div.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
}

.source-card {
    background: #ffffff;
    border-left: 5px solid #7c3aed;
    padding: 14px;
    border-radius: 10px;
    margin: 8px 0;
}

.info-card {
    background: white;
    padding: 16px;
    border-radius: 14px;
    border: 1px solid #ddd6fe;
    text-align: center;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="main-title">
    <h1>🤖 Intelligent RAG HR Assistant</h1>
    <p>Your Smart AI-Powered Human Resource Helpdesk</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 💜 HR Assistant")
    st.write("Welcome! Ask questions about company HR policies.")

    st.divider()

    st.markdown("### 📚 Available Topics")
    st.write("🟣 Leave Policies")
    st.write("🔵 Salary & Benefits")
    st.write("🟢 Work From Home")
    st.write("🟠 Travel & Expenses")
    st.write("🔴 Code of Conduct")
    st.write("🟡 Employee Guidelines")

    st.divider()

    st.markdown("### ✨ Features")
    st.write("• AI-powered answers")
    st.write("• PDF document retrieval")
    st.write("• Source and page references")
    st.write("• HR policy-based responses")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- API CONNECTION ----------------
try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception:
    st.error("Gemini API key is missing. Please configure it in Streamlit Secrets.")
    st.stop()

# ---------------- LOAD DOCUMENTS ----------------
@st.cache_data
def load_documents():
    documents = []
    folder = "hr_documents"

    if not os.path.exists(folder):
        raise FileNotFoundError("hr_documents folder not found.")

    for filename in os.listdir(folder):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(folder, filename)
            reader = PdfReader(path)

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""

                if text.strip():
                    documents.append({
                        "text": text,
                        "source": filename,
                        "page": page_number
                    })

    if not documents:
        raise ValueError("No readable HR PDF documents found.")

    return documents


documents = load_documents()

# ---------------- CREATE CHUNKS ----------------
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

# ---------------- RETRIEVAL ----------------
def retrieve_context(question):
    question_words = set(
        re.findall(r"[a-zA-Z0-9]+", question.lower())
    )

    stop_words = {
        "the", "is", "are", "a", "an", "of", "to",
        "in", "for", "what", "how", "when", "does",
        "do", "can", "i", "we", "you", "and", "on",
        "who", "which", "where", "with", "my"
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


# ---------------- AI ANSWER ----------------
def ask_bot(question):
    results = retrieve_context(question)

    if not results:
        return (
            "This information is not available in the provided HR documents.",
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
supporting your answer.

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


# ---------------- CHAT INTERFACE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown("### 💬 Chat with your HR Assistant")
st.caption("Ask anything related to the available company HR documents.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            st.markdown("#### 📄 Retrieved PDF Sources")

            for source in message["sources"]:
                with st.expander(
                    f"📘 {source['source']} | Page {source['page']}"
                ):
                    st.write(source["text"])

question = st.chat_input("✨ Type your HR question here...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching HR documents and generating answer..."):
            try:
                answer, sources = ask_bot(question)

                st.markdown(answer)

                if sources:
                    st.markdown("#### 📄 Retrieved PDF Sources")

                    for source in sources:
                        with st.expander(
                            f"📘 {source['source']} | Page {source['page']}"
                        ):
                            st.write(source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")

# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
<div style="text-align:center; color:#6366f1; padding:12px;">
    <b>💜 Intelligent RAG HR Assistant</b><br>
    <small>Powered by Retrieval-Augmented Generation | Gemini AI | Streamlit</small>
</div>
""", unsafe_allow_html=True)
