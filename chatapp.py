import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        for page in PdfReader(pdf).pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    # Optimized chunk sizes for accurate retrieval and context window balance
    return RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200).split_text(text)

def get_vector_store(chunks):
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    FAISS.from_texts(chunks, embedding=emb).save_local("faiss_index")

def answer_question(q):
    emb  = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db   = FAISS.load_local("faiss_index", emb, allow_dangerous_deserialization=True)
    docs = db.similarity_search(q)
    prompt = PromptTemplate(
        template="Answer as detailed as possible from the context.\n"
                 "If not in context say 'answer is not available in the context'.\n"
                 "Context:\n{context}\nQuestion:\n{question}\nAnswer:",
        input_variables=["context", "question"]
    )
    chain = load_qa_chain(
        ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3),
        chain_type="stuff", prompt=prompt
    )
    return chain({"input_documents": docs, "question": q}, return_only_outputs=True)["output_text"]


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="DocMind · PDF Chat", page_icon="📜", layout="wide")

# ── CSS — only style overrides, never touch layout or visibility ───────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght=400;500;600;700&family=Plus+Jakarta+Sans:wght=700;800&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: #0D0D1A !important;
    font-family: 'Inter', sans-serif !important;
}

/* Main content padding */
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 0 !important;
}

/* Remove white bar below chat input */
[data-testid="stBottom"] {
    background: #0D0D1A !important;
}
[data-testid="stBottom"] > div {
    background: #0D0D1A !important;
}

/* ── Sidebar background only ── */
[data-testid="stSidebar"] {
    background: #12121E !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(124,58,237,0.05) !important;
    border: 1.5px dashed rgba(124,58,237,0.4) !important;
    border-radius: 12px !important;
}

/* ── Sidebar button ── */
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #7C3AED, #4F46E5) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    width: 100% !important;
    padding: 0.65rem !important;
    box-shadow: 0 4px 18px rgba(124,58,237,0.4) !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    opacity: 0.85 !important;
    transform: translateY(-1px) !important;
}

/* ── Main area text colors ── */
h1, h2, h3 { color: #F0EFFF !important; }
p, li { color: #9090B0 !important; }

/* ── FIXED Chat input styling container ── */
[data-testid="stChatInput"] {
    background: #1C1C2E !important;
    border: 1.5px solid rgba(124,58,237,0.4) !important;
    border-radius: 14px !important;
    padding: 4px 8px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2) !important;
}
            
[data-testid="stChatInput"] > div {
    background: #1C1C2E !important;
}

[data-testid="stChatInput"] textarea {
    background: transparent !important;
    border: none !important;
    color: #000000 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.93rem !important;
    caret-color: #7C3AED !important;
    box-shadow: none !important;
    padding-top: 8px !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #6B6B9A !important; }

/* Fixed button alignment alignment pinning inside frame */
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #7C3AED, #4F46E5) !important;
    border-radius: 10px !important;
    border: none !important;
    right: 8px !important;
    bottom: 8px !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: rgba(124,58,237,0.08) !important;
    border: 1px solid rgba(124,58,237,0.2) !important;
    border-radius: 12px !important;
    padding: 0.75rem 1rem !important;
}
[data-testid="stMetricLabel"] { color: #6B6B9A !important; font-size: 0.78rem !important; }
[data-testid="stMetricValue"] { color: #C4B5FD !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: rgba(124,58,237,0.3); border-radius: 99px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
if "messages"   not in st.session_state: st.session_state.messages   = []
if "pdfs_ready" not in st.session_state: st.session_state.pdfs_ready = False
if "doc_count"  not in st.session_state: st.session_state.doc_count  = 0


# ══════════════════════════════════════════════════════
# SIDEBAR  — 100% native Streamlit widgets
# ══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📄 DocMind")
    st.caption("PDF Intelligence Platform")
    st.divider()

    if st.session_state.pdfs_ready:
        st.success(f"✅ {st.session_state.doc_count} document(s) ready")
    else:
        st.warning("⏳ No documents loaded yet")

    st.markdown("**Upload your PDFs**")
    pdf_docs = st.file_uploader(
        "Drop PDFs here",
        accept_multiple_files=True,
        type=["pdf"],
        label_visibility="collapsed"
    )

    if st.button("⚡ Process Documents", use_container_width=True):
        if not pdf_docs:
            st.error("Please upload at least one PDF first.")
        else:
            with st.spinner("Reading & indexing…"):
                get_vector_store(get_text_chunks(get_pdf_text(pdf_docs)))
                st.session_state.pdfs_ready = True
                st.session_state.doc_count  = len(pdf_docs)
                st.session_state.messages   = []
            st.success(f"✓ Indexed {len(pdf_docs)} document(s)!")

    if st.session_state.messages:
        if st.button("🗑 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.caption("Built with ❤️ by [Anantha Gopi](https://github.com/Ananthagopi07)")


# ══════════════════════════════════════════════════════
# MAIN AREA  — 100% native Streamlit, styled via CSS
# ══════════════════════════════════════════════════════

# ── Header ─────────────────────────────────────────────
col_title, col_badge = st.columns([8, 1])
with col_title:
    st.markdown("# Multi-PDF Chat Agent")
    st.caption("Ask questions across all your uploaded documents")
with col_badge:
    st.markdown("""
    <div style="margin-top:1.5rem;background:rgba(124,58,237,0.15);
                border:1px solid rgba(124,58,237,0.35);color:#9B87F7;
                font-size:0.65rem;font-weight:700;letter-spacing:0.1em;
                text-transform:uppercase;padding:0.25rem 0.65rem;
                border-radius:6px;text-align:center;width:fit-content;">
        AI POWERED
    </div>""", unsafe_allow_html=True)
st.divider()

# ── Empty / hero state ─────────────────────────────────
if not st.session_state.messages:

    # Centred robot + headline using columns
    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.markdown("""
        <div style="text-align:center;padding:2.5rem 0 1rem;">
            <div style="font-size:3.5rem;margin-bottom:1rem;">🤖</div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif;
                        font-size:1.6rem;font-weight:800;
                        background:linear-gradient(135deg,#C4B5FD,#818CF8);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        line-height:1.3;margin-bottom:0.75rem;">
                Ask anything about<br>your documents
            </div>
            <div style="font-size:0.9rem;color:#555580;line-height:1.7;max-width:340px;margin:0 auto;">
                Upload your PDFs on the left, process them,
                then have a natural conversation with your content.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Step cards — native st.columns, styled with metric-like boxes
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(label="Step 1", value="📤 Upload", delta="Add PDFs in the sidebar")
    with c2:
        st.metric(label="Step 2", value="⚡ Process", delta="Click Process Documents")
    with c3:
        st.metric(label="Step 3", value="💬 Ask", delta="Type your question below")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

# ── Chat messages ──────────────────────────────────────
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# ── Chat input ─────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your documents…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents…"):
            try:
                reply = answer_question(prompt) if st.session_state.pdfs_ready else \
                        "⚠️ Please upload and process your PDFs first using the sidebar on the left."
            except Exception as e:
                reply = f"⚠️ Something went wrong: {e}"
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})