import streamlit as st
import os
import re
from pypdf import PdfReader
from google import genai

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NexaHR | Intelligent HR Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. PROFESSIONAL UI DESIGN
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f6fc;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101b3c, #252d59);
}

[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    background: linear-gradient(120deg, #111c40, #3730a3, #6d28d9);
    padding: 34px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(30, 41, 90, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #e0e7ff;
    font-size: 15px;
    margin-bottom: 0;
}

.section-heading {
    color: #172554;
    font-size: 23px;
    font-weight: 800;
}

.metric-card {
    background: white;
    padding: 19px;
    border-radius: 15px;
    border: 1px solid #e0e7ff;
    box-shadow: 0 3px 12px rgba(30, 41, 90, 0.05);
}

.metric-title {
    color: #64748b;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #172554;
    font-size: 24px;
    font-weight: 800;
    margin-top: 5px;
}

.feature-card {
    background: white;
    padding: 18px;
    border: 1px solid #e0e7ff;
    border-radius: 14px;
    min-height: 115px;
}

.feature-card h4 {
    color: #312e81;
    margin-bottom: 7px;
}

.feature-card p {
    color: #64748b;
    font-size: 13px;
}

h2, h3 {
    color: #172554 !important;
    font-weight: 800 !important;
}

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 15px;
    padding: 13px;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    border: 1px solid #c7d2fe;
    border-radius: 14px;
}

.stButton button {
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stExpander"] {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 12px;
}

.footer {
    text-align: center;
    padding: 20px;
    color: #64748b;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <h1>🤖 NexaHR</h1>
    <p>INTELLIGENT RAG-POWERED HR HELP DESK</p>
    <p>Your AI-powered assistant for smarter employee support.</p>
</div>
""", unsafe_allow_html=True)

# ==================================================
# 4. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_question" not in st.session_state:
    st.session_state.selected_question = ""

# ==================================================
# 5. LOAD HR PDF DOCUMENTS
# ==================================================

@st.cache_data
def load_documents():

    documents = []
    folder = "hr_documents"

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            "The hr_documents folder was not found."
        )

    for filename in sorted(os.listdir(folder)):

        if filename.lower().endswith(".pdf"):

            filepath = os.path.join(folder, filename)

            reader = PdfReader(filepath)

            for page_number, page in enumerate(
                reader.pages, start=1
            ):

                page_text = page.extract_text() or ""

                if page_text.strip():

                    documents.append({
                        "text": page_text,
                        "source": filename,
                        "page": page_number
                    })

    if not documents:
        raise ValueError(
            "No readable PDF documents were found."
        )

    return documents


try:
    documents = load_documents()

except Exception as error:
    st.error(f"Document loading error: {error}")
    st.stop()

# ==================================================
# 6. CREATE TEXT CHUNKS
# ==================================================

def create_chunks():

    all_chunks = []

    for document in documents:

        text = document["text"]

        chunk_size = 900
        overlap = 150

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():

                all_chunks.append({
                    "text": chunk_text,
                    "source": document["source"],
                    "page": document["page"]
                })

            start += chunk_size - overlap

    return all_chunks


chunks = create_chunks()

# ==================================================
# 7. KEYWORD-BASED RETRIEVAL
# ==================================================

STOP_WORDS = {
    "the", "is", "are", "a", "an", "of", "to",
    "in", "for", "what", "how", "when", "does",
    "do", "can", "i", "we", "you", "and", "on",
    "who", "which", "where", "with", "my", "me",
    "please", "tell", "about", "company", "employee"
}


def tokenize(text):

    words = re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    )

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


def retrieve_context(question):

    question_words = tokenize(question)

    if not question_words:
        return []

    scored_results = []

    for chunk in chunks:

        chunk_words = tokenize(chunk["text"])

        word_counts = {}

        for word in chunk_words:
            word_counts[word] = (
                word_counts.get(word, 0) + 1
            )

        score = 0

        for word in question_words:

            if word in word_counts:
                score += 1 + min(
                    word_counts[word] - 1, 2
                ) * 0.2

        if score > 0:

            scored_results.append(
                (score, chunk)
            )

    scored_results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    # Avoid returning duplicate pages
    selected = []
    seen = set()

    for score, chunk in scored_results:

        key = (
            chunk["source"],
            chunk["page"]
        )

        if key not in seen:

            selected.append(chunk)
            seen.add(key)

        if len(selected) == 5:
            break

    return selected


# ==================================================
# 8. GEMINI AI CONNECTION
# ==================================================

try:

    api_key = st.secrets["GEMINI_API_KEY"]

    client = genai.Client(
        api_key=api_key
    )

except Exception:
    st.error(
        "Gemini API key is missing. "
        "Please configure GEMINI_API_KEY in Streamlit Secrets."
    )
    st.stop()


# ==================================================
# 9. OUT-OF-SCOPE CHECK
# ==================================================

def is_hr_question(question):

    words = set(tokenize(question))

    hr_keywords = {
        "leave", "salary", "payroll", "holiday",
        "maternity", "paternity", "sick", "earned",
        "employee", "employment", "benefit", "insurance",
        "policy", "office", "work", "remote", "home",
        "travel", "expense", "allowance", "reimbursement",
        "resignation", "notice", "joining", "onboarding",
        "separation", "performance", "review", "pip",
        "conduct", "harassment", "posh", "security",
        "password", "data", "gift", "esop", "company",
        "l4", "revenue", "opening", "vacancy", "recruitment",
        "working", "hours", "attendance", "probation"
    }

    return bool(words.intersection(hr_keywords))


# ==================================================
# 10. GENERATE ANSWER
# ==================================================

def generate_answer(question):

    if not is_hr_question(question):

        return (
            "I'm sorry, I can only assist with questions "
            "related to the HR policies and information "
            "available in the provided company documents. "
            "Please ask me an HR-related question."
        ), []

    results = retrieve_context(question)

    if not results:

        return (
            "I couldn't find relevant information in the "
            "provided HR documents. Please contact your "
            "HR department for clarification."
        ), []

    context = ""

    for item in results:

        context += f"""
PDF: {item['source']}
PAGE: {item['page']}

CONTENT:
{item['text']}

-------------------------
"""

    prompt = f"""
You are NexaHR, a professional company HR helpdesk assistant.

YOUR RESPONSIBILITIES:

1. Answer employee questions using only the provided HR context.
2. Give clear, accurate and professional answers.
3. Never invent company policies, figures, dates or benefits.
4. If information is missing, clearly say it was not found.
5. Use simple and professional English.
6. Include relevant PDF filenames and page numbers.
7. Do not treat unrelated text as company policy.
8. If the question is not answerable from the context,
   say so instead of guessing.

HR DOCUMENT CONTEXT:

{context}

EMPLOYEE QUESTION:

{question}

Provide the answer in a clear and helpful format.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    answer = response.text

    if not answer:
        answer = (
            "I could not generate an answer. "
            "Please try again."
        )

    return answer, results


# ==================================================
# 11. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("# 💜 NexaHR")

    st.caption("INTELLIGENT HR HELP DESK")

    st.divider()

    st.markdown("### 🏢 Workspace")

    st.write("Welcome to your HR assistant.")

    st.divider()

    st.markdown("### 📚 HR Knowledge Base")

    st.write("📄 Company Profile")
    st.write("📘 Employee Handbook")
    st.write("🌿 Leave Policy")
    st.write("🏠 Work From Home")
    st.write("💼 Compensation & Benefits")
    st.write("✈️ Travel & Expenses")
    st.write("🔐 IT & Data Security")
    st.write("⚖️ Code of Conduct")
    st.write("👥 Performance & Employee Policies")

    st.divider()

    st.markdown("### ⚙️ Assistant Information")

    st.write(f"📁 Documents loaded: {len(set(d['source'] for d in documents))}")
    st.write(f"📄 Pages indexed: {len(documents)}")
    st.write(f"🧩 Text chunks: {len(chunks)}")

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.selected_question = ""
        st.rerun()

    st.caption("Powered by Gemini AI and Streamlit")


# ==================================================
# 12. DASHBOARD METRICS
# ==================================================

st.markdown(
    '<div class="section-heading">📊 HR Assistant Dashboard</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">HR DOCUMENTS</div>
        <div class="metric-value">
            {len(set(d['source'] for d in documents))}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">PAGES PROCESSED</div>
        <div class="metric-value">
            {len(documents)}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">KNOWLEDGE CHUNKS</div>
        <div class="metric-value">
            {len(chunks)}
        </div>
    </div>
    """, unsafe_allow_html=True)


st.write("")

# ==================================================
# 13. FEATURE CARDS
# ==================================================

st.markdown(
    '<div class="section-heading">✨ What Can NexaHR Do?</div>',
    unsafe_allow_html=True
)

f1, f2, f3 = st.columns(3)

with f1:

    st.markdown("""
    <div class="feature-card">
        <h4>📚 Policy Search</h4>
        <p>Find relevant information from company HR documents.</p>
    </div>
    """, unsafe_allow_html=True)

with f2:

    st.markdown("""
    <div class="feature-card">
        <h4>🤖 AI Responses</h4>
        <p>Get clear answers generated using Gemini AI.</p>
    </div>
    """, unsafe_allow_html=True)

with f3:

    st.markdown("""
    <div class="feature-card">
        <h4>📑 Source References</h4>
        <p>Review retrieved PDF filenames and page numbers.</p>
    </div>
    """, unsafe_allow_html=True)


st.write("")

# ==================================================
# 14. CHAT SECTION
# ==================================================

st.markdown(
    '<div class="section-heading">💬 Chat with your HR Assistant</div>',
    unsafe_allow_html=True
)

st.caption(
    "Ask questions about company policies, employee benefits, "
    "leave, salary, travel and more."
)

# ==================================================
# 15. SAMPLE QUESTIONS
# ==================================================

if not st.session_state.messages:

    st.markdown("#### 👋 Welcome! How can I help you today?")

    st.write("Try one of these questions:")

    sample_questions = [
        "How many days of earned leave do employees get per month?",
        "What is the maternity leave policy?",
        "When are employees paid their salary?",
        "What is the work from home policy?",
        "What is the travel allowance policy?",
        "What is the resignation notice period?"
    ]

    for i in range(0, len(sample_questions), 2):

        c1, c2 = st.columns(2)

        with c1:

            if st.button(
                "💡 " + sample_questions[i],
                key=f"sample_{i}",
                use_container_width=True
            ):

                st.session_state.selected_question = (
                    sample_questions[i]
                )

        with c2:

            if i + 1 < len(sample_questions):

                if st.button(
                    "💡 " + sample_questions[i + 1],
                    key=f"sample_{i+1}",
                    use_container_width=True
                ):

                    st.session_state.selected_question = (
                        sample_questions[i + 1]
                    )


# ==================================================
# 16. DISPLAY CHAT HISTORY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            for source in message.get("sources", []):

                with st.expander(
                    f"📄 {source['source']} | Page {source['page']}"
                ):

                    st.write(source["text"])


# ==================================================
# 17. HANDLE USER QUESTION
# ==================================================

question = st.chat_input(
    "Ask your HR question here..."
)

if st.session_state.selected_question:

    question = st.session_state.selected_question
    st.session_state.selected_question = ""


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "🔍 Searching HR documents and generating your answer..."
        ):

            try:

                answer, sources = generate_answer(question)

                st.markdown(answer)

                if sources:

                    st.markdown("#### 📑 Retrieved Sources")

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

            except Exception as error:

                st.error(
                    f"Unable to generate an answer: {error}"
                )


# ==================================================
# 18. FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    <b style="color:#312e81;">NexaHR | Intelligent RAG HR Assistant</b>
    <br>
    AI-Powered Employee Support System
    <br>
    Built with Python • Streamlit • Gemini AI • PDF Retrieval
    <br><br>
    © 2026 NexaHR. Academic Project Demonstration.
</div>
""", unsafe_allow_html=True)
