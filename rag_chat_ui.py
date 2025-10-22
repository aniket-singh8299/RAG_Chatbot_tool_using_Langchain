import streamlit as st
import os
import tempfile
from langchain_community.vectorstores import FAISS
from rag_backend_api import DataLoader, RAGSystem, _format_sources

# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_db_created" not in st.session_state:
    st.session_state.vector_db_created = False
if "rag_system" not in st.session_state:
    st.session_state.rag_system = RAGSystem()
if "current_db" not in st.session_state:
    st.session_state.current_db = None

# --- Utility: Create Vector DB ---
def create_vector_db(uploaded_files, db_name):
    loader = DataLoader()
    documents = []

    with tempfile.TemporaryDirectory() as temp_dir:
        for file in uploaded_files:
            file_path = os.path.join(temp_dir, file.name)
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())

            if file.name.endswith('.pdf'):
                documents.extend(loader.load_pdf(file_path))
            elif file.name.endswith('.csv'):
                documents.extend(loader.load_csv(file_path))

        vectorstore = FAISS.from_documents(documents, st.session_state.rag_system.embeddings)
        vectorstore.save_local(db_name)
    return True

# --- App Title ---
st.set_page_config(page_title="📄 Custom Chatbot", layout="wide")
st.title("🤖 Chatbot with Your Custom Documents")

# --- Sidebar: Current DB Info ---
with st.sidebar:
    st.header("📁 Vector Database")
    if st.session_state.vector_db_created:
        st.success(f"Connected to DB: **{st.session_state.current_db}**")
        if st.button("🔄 Reset / Upload New DB"):
            st.session_state.vector_db_created = False
            st.session_state.current_db = None
            st.session_state.messages = []
            st.rerun()

# --- Tabs Layout ---
tab1, tab2 = st.tabs(["📤 Upload & Create DB", "💬 Chat Interface"])

# --- Tab 1: Upload and Create DB ---
with tab1:
    st.subheader("📤 Upload Documents & Create Vector DB")
    db_name = st.text_input("Enter Vector DB Name", key="db_name")

    uploaded_files = st.file_uploader(
        "Upload Files (PDF/CSV)",
        type=["pdf", "csv"],
        accept_multiple_files=True,
        help="Upload PDF or CSV files (max 1 CSV supported)",
    )

    if uploaded_files:
        st.info(f"{len(uploaded_files)} file(s) selected:")
        for file in uploaded_files:
            st.write(f"- 📄 `{file.name}`")

    create_disabled = st.session_state.vector_db_created

    if st.button("🚀 Create Vector Database", disabled=create_disabled):
        if not db_name:
            st.error("❗ Please enter a database name")
        elif not uploaded_files:
            st.error("❗ Please upload at least one document")
        else:
            with st.spinner("🔧 Creating vector database..."):
                try:
                    create_vector_db(uploaded_files, db_name)
                    st.session_state.vector_db_created = True
                    st.session_state.current_db = db_name
                    st.success("✅ Vector database created successfully!")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

# --- Tab 2: Chat Interface ---
with tab2:
    st.subheader("💬 Chat with Your Data")

    available_dbs = [d for d in os.listdir() if os.path.isdir(d) and "index.faiss" in os.listdir(d)]

    if not available_dbs:
        st.warning("⚠️ No vector databases available. Please create one first.")
        st.stop()

    selected_db = st.selectbox(
        "Select Available Database",
        available_dbs,
        index=available_dbs.index(st.session_state.current_db) if st.session_state.current_db in available_dbs else 0,
        disabled=not available_dbs
    )

    if selected_db:
        if "retriever" not in st.session_state or st.session_state.current_db != selected_db:
            st.session_state.retriever = st.session_state.rag_system.create_retriever(selected_db)
            st.session_state.chain = st.session_state.rag_system.create_chain(st.session_state.retriever)
            st.session_state.current_db = selected_db

        chat_placeholder = st.empty()

        def render_messages():
            with chat_placeholder.container():
                for message in st.session_state.messages:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])
                        if "sources" in message and message["sources"]:
                            with st.expander("📌 View Sources"):
                                st.write(message["sources"])

        render_messages()

        prompt = st.chat_input("Ask your question here...")

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            render_messages()  # Show user message

            with st.spinner("Thinking... 🤔"):
                try:
                    result = st.session_state.chain.invoke({"question": prompt})
                    answer = result.get("answer", "I don't have an answer for that.")
                    file_extension = os.path.splitext(st.session_state.current_db)[1] if "." in st.session_state.current_db else ".pdf"

                    if file_extension == '.pdf':
                        sources = _format_sources(result.get('source_documents', [])) if result.get('source_documents') else None
                    else:
                        sources = result['source_documents'][0].metadata if result.get('source_documents') else None

                except Exception as e:
                    answer = f"❌ Error processing your request: {str(e)}"
                    sources = None

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })
            render_messages()  # Show assistant message
