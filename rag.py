import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# LangChain & embeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# OCR tools
import pytesseract
from pdf2image import convert_from_path
from PIL import Image

# ───────────────────────────────────────────────────────────────
# ENV + PAGE SETUP
# ───────────────────────────────────────────────────────────────
load_dotenv()
st.set_page_config(page_title="📄 Corporate RAG Chatbot", layout="wide")

st.markdown("""
    <h1 style='text-align:center; color:#2C3E50;'>📄 Corporate RAG Chatbot</h1>
    <p style='text-align:center; color:#34495E;'>Upload PDFs → Ask questions → Get answers (strictly from uploaded docs)</p>
""", unsafe_allow_html=True)

# ───────────────────────────────────────────────────────────────
# SIDEBAR CONFIG
# ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key_input = st.text_input("Groq API Key (Optional)", type="password")
    st.caption("If left blank, GROQ_API_KEY from .env will be used")

api_key = api_key_input or os.getenv("GROQ_API_KEY")
if not api_key:
    st.warning("🔑 Please enter your Groq API Key or set GROQ_API_KEY in .env.")
    st.stop()

# ───────────────────────────────────────────────────────────────
# EMBEDDINGS + LLM INIT
# ───────────────────────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.3-70b-versatile")

# ───────────────────────────────────────────────────────────────
# FILE UPLOAD SECTION
# ───────────────────────────────────────────────────────────────
uploaded_files = st.file_uploader("📚 Upload PDF files", type="pdf", accept_multiple_files=True)
if not uploaded_files:
    st.info("Please upload one or more PDFs to start.")
    st.stop()

all_docs = []

# Optional: set path to Tesseract (only needed if you installed it manually on Windows)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

for uploaded_file in uploaded_files:
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp.flush()

            loader = PDFPlumberLoader(tmp.name)
            docs = loader.load()
            docs = [d for d in docs if d.page_content and d.page_content.strip()]

            # OCR fallback if no text found
            if not docs:
                st.warning(f"No text found in {uploaded_file.name} — applying OCR...")
                pages = convert_from_path(tmp.name)
                ocr_texts = []
                for i, page in enumerate(pages):
                    text = pytesseract.image_to_string(page)
                    if text.strip():
                        ocr_texts.append(f"Page {i+1}:\n{text}")

                if ocr_texts:
                    combined_text = "\n\n".join(ocr_texts)
                    docs = [Document(page_content=combined_text, metadata={"source": uploaded_file.name})]
                else:
                    st.error(f"OCR also failed to extract text from {uploaded_file.name}.")
                    continue

            all_docs.extend(docs)

    except Exception as e:
        st.error(f"Error loading {uploaded_file.name}: {str(e)}")

if not all_docs:
    st.error("❌ No text could be extracted from any of the PDFs (even with OCR).")
    st.stop()

st.success(f"✅ Loaded {len(all_docs)} pages of text from {len(uploaded_files)} PDFs")

# ───────────────────────────────────────────────────────────────
# TEXT CHUNKING
# ───────────────────────────────────────────────────────────────
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
splits = text_splitter.split_documents(all_docs)

if not splits:
    st.error("❌ No text chunks were created. Try smaller chunk_size or check PDF text extraction.")
    st.stop()

# ───────────────────────────────────────────────────────────────
# VECTOR STORE + RETRIEVER
# ───────────────────────────────────────────────────────────────
vectorstore = Chroma.from_documents(splits, embeddings)
retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 20})
st.sidebar.write(f"🔍 Indexed {len(splits)} chunks for retrieval")

# ───────────────────────────────────────────────────────────────
# PROMPTS
# ───────────────────────────────────────────────────────────────
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that rewrites the user's latest question into a standalone search query using chat history for context."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a STRICT RAG assistant. Answer ONLY using the provided context.\n"
               "If the answer is not found, reply exactly: 'Out of scope - not found in provided documents.'\n\nContext:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# ───────────────────────────────────────────────────────────────
# SESSION STATE + CHAT HISTORY
# ───────────────────────────────────────────────────────────────
if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}

def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

# ───────────────────────────────────────────────────────────────
# CHAT UI
# ───────────────────────────────────────────────────────────────
session_id = st.text_input("🆔 Session ID", value="default_session")
user_q = st.chat_input("💬 Ask a question...")

def _join_docs(docs, max_chars=7000):
    chunks, total = [], 0
    for d in docs:
        piece = d.page_content
        if total + len(piece) > max_chars:
            break
        chunks.append(piece)
        total += len(piece)
    return "\n\n---\n\n".join(chunks)

if user_q:
    history = get_history(session_id)

    rewrite_msgs = contextualize_q_prompt.format_messages(
        chat_history=history.messages, input=user_q
    )
    try:
        standalone_q = llm.invoke(rewrite_msgs).content.strip()
    except Exception as e:
        st.error(f"LLM rewrite error: {e}")
        st.stop()

    docs = retriever.invoke(standalone_q)
    if not docs:
        st.chat_message("assistant").write("Out of scope - not found in provided documents.")
        st.stop()

    context_str = _join_docs(docs)

    qa_msgs = qa_prompt.format_messages(
        chat_history=history.messages, input=user_q, context=context_str
    )
    try:
        answer = llm.invoke(qa_msgs).content
    except Exception as e:
        st.error(f"LLM answer error: {e}")
        st.stop()

    st.chat_message("user").write(user_q)
    st.chat_message("assistant").write(answer)
    history.add_user_message(user_q)
    history.add_ai_message(answer)

    with st.expander("🧪 Debug: Rewritten Query & Retrieved Chunks"):
        st.write("**Rewritten Query:**")
        st.code(standalone_q or "(empty)", language="text")
        st.write(f"**Retrieved {len(docs)} chunk(s)**")
        for i, doc in enumerate(docs, 1):
            st.markdown(f"**{i}. {doc.metadata.get('source','Unknown')}**")
            st.write(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))

st.sidebar.success("🚀 Chatbot ready!")

