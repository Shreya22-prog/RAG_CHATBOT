import streamlit as st
import os
from pypdf import PdfReader
from dotenv import load_dotenv

# LangChain Imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Streamlit Page Setup
st.set_page_config(
    page_title="DocuSphere | Premium RAG Chatbot",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
        /* Import premium Google fonts */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap');
        
        /* Font styles */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        
        .main-title {
            font-family: 'Outfit', sans-serif;
            background: linear-gradient(135deg, #6C63FF, #3F3D56, #2F2E41);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
            letter-spacing: -1px;
        }
        
        .subtitle {
            font-family: 'Inter', sans-serif;
            color: #718096;
            font-size: 1.15rem;
            font-weight: 400;
            margin-bottom: 2rem;
        }
        
        /* Card component styling */
        .glass-card {
            background: rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 24px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            margin-bottom: 1.5rem;
        }
        
        /* Sidebar layout & style tweaks */
        .sidebar-header {
            font-family: 'Outfit', sans-serif;
            font-size: 1.5rem;
            font-weight: 700;
            color: #3182CE;
            margin-bottom: 1rem;
        }
        
        /* Custom footer */
        .custom-footer {
            text-align: center;
            padding: 20px;
            color: #A0AEC0;
            font-size: 0.85rem;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
            margin-top: 4rem;
        }
        
        /* Custom badge */
        .status-badge {
            background-color: #EBF8FF;
            color: #2B6CB0;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            display: inline-block;
            margin-bottom: 1rem;
        }
    </style>
""", unsafe_allow_html=True)


# Initialize Session States
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# Helper functions
def process_pdf_files(pdf_files):
    """Extracts text from uploaded PDF files and converts them to LangChain Document structures."""
    documents = []
    
    for pdf_file in pdf_files:
        try:
            pdf_reader = PdfReader(pdf_file)
            for page_num, page in enumerate(pdf_reader.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": pdf_file.name,
                                "page": page_num
                            }
                        )
                    )
        except Exception as e:
            st.error(f"Error parsing file '{pdf_file.name}': {str(e)}")
            
    return documents


def get_text_chunks(documents):
    """Splits document content into smaller chunks for dense vector embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return text_splitter.split_documents(documents)


def create_vector_index(chunks, api_key):
    """Generates embeddings using Gemini API and populates the FAISS Vector Database."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def get_conversational_rag_chain(vector_store, api_key):
    """Sets up a state-of-the-art Conversational QA pipeline using LangChain."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.3
    )
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    
    # 1. Create history-aware retriever
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    # 2. Create QA chain
    system_prompt = (
        "You are an expert document assistant. Answer the user's question "
        "accurately and professionally based ONLY on the provided context below. "
        "If the answer cannot be found in the context, clearly state that the "
        "information is not available in the uploaded documents. "
        "Keep responses well-structured and informative.\n\n"
        "Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # 3. Combine into final RAG chain
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


# Sidebar layout
with st.sidebar:
    st.markdown('<div class="sidebar-header">🛡️ Configuration</div>', unsafe_allow_html=True)
    
    # Check for environmental credentials first
    env_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    
    if env_key:
        api_key = env_key
        st.success("Gemini API Key loaded from environment!")
    else:
        api_key = st.text_input("Google Gemini API Key:", type="password", placeholder="AIzaSy...")
        st.markdown("[Get a Gemini API Key](https://aistudio.google.com/)")
        
    st.divider()
    
    st.markdown('<div class="sidebar-header">📁 Document Upload</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files:",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    if st.button("Process Documents", use_container_width=True, type="primary"):
        if not api_key:
            st.error("Please configure a valid Google Gemini API Key first.")
        elif not uploaded_files:
            st.error("Please upload at least one PDF file.")
        else:
            with st.spinner("Step 1/3: Reading and parsing PDF files..."):
                docs = process_pdf_files(uploaded_files)
                
            if not docs:
                st.error("No valid text could be extracted from the uploaded PDFs.")
            else:
                with st.spinner("Step 2/3: Chunking documents for analysis..."):
                    chunks = get_text_chunks(docs)
                    
                with st.spinner("Step 3/3: Embedding chunks & generating FAISS vector store..."):
                    try:
                        vector_store = create_vector_index(chunks, api_key)
                        st.session_state.vector_store = vector_store
                        st.session_state.processed_files = [f.name for f in uploaded_files]
                        st.success(f"Success! Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s).")
                    except Exception as e:
                        st.error(f"Failed to generate embeddings: {str(e)}")
                        st.warning("Please ensure your Google Gemini API Key is valid and active.")

    if st.session_state.processed_files:
        st.divider()
        st.markdown('<div class="sidebar-header">📄 Active Documents</div>', unsafe_allow_html=True)
        for name in st.session_state.processed_files:
            st.text(f"✅ {name}")
            
    if st.button("Clear Conversation & Data", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.vector_store = None
        st.session_state.processed_files = []
        st.rerun()


# Main Application Page
st.markdown('<div class="main-title">DocuSphere AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Secure, semantic, and contextual answers from your PDF documents.</div>', unsafe_allow_html=True)

# Main container display
if not st.session_state.vector_store:
    st.markdown("""
        <div class="glass-card">
            <h3>👋 Welcome to DocuSphere RAG Platform!</h3>
            <p>To begin asking questions about your documents, follow these quick steps:</p>
            <ol>
                <li>Provide your <b>Google Gemini API Key</b> in the sidebar configuration (or set it in your <code>.env</code> file).</li>
                <li>Upload one or more <b>PDF documents</b>.</li>
                <li>Click <b>Process Documents</b> to build the semantic search indices.</li>
            </ol>
            <p>Once processed, a conversational chat window will activate here, letting you query your documents directly with source citations!</p>
        </div>
    """, unsafe_allow_html=True)
else:
    # Status indicators
    st.markdown('<span class="status-badge">🟢 RAG System Online</span>', unsafe_allow_html=True)
    
    # Display message history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Display source citations if available
            if "sources" in msg and msg["sources"]:
                with st.expander("🔍 View Retrieved Sources"):
                    for idx, doc in enumerate(msg["sources"]):
                        source_name = doc.get("source", "Unknown")
                        page_num = doc.get("page", "Unknown")
                        content_preview = doc.get("content", "")
                        st.markdown(f"**Source {idx+1}:** `{source_name}` — Page {page_num}")
                        st.info(content_preview)

    # Input box for user query
    if user_query := st.chat_input("Ask a question about your documents:"):
        
        # Display user message in chat
        with st.chat_message("user"):
            st.markdown(user_query)
            
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        
        # Generate assistant response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            with st.spinner("Synthesizing context and generating response..."):
                try:
                    # Get RAG pipeline
                    rag_chain = get_conversational_rag_chain(st.session_state.vector_store, api_key)
                    
                    # Transform message history into LangChain instances
                    langchain_history = []
                    for msg in st.session_state.chat_history[:-1]:
                        if msg["role"] == "user":
                            langchain_history.append(HumanMessage(content=msg["content"]))
                        elif msg["role"] == "assistant":
                            langchain_history.append(AIMessage(content=msg["content"]))
                            
                    # Query chain
                    response = rag_chain.invoke({
                        "input": user_query,
                        "chat_history": langchain_history
                    })
                    
                    answer = response["answer"]
                    retrieved_docs = response.get("context", [])
                    
                    # Update response placeholder
                    response_placeholder.markdown(answer)
                    
                    # Extract source metadata to display
                    sources = []
                    for doc in retrieved_docs:
                        sources.append({
                            "source": doc.metadata.get("source", "Unknown"),
                            "page": doc.metadata.get("page", "Unknown"),
                            "content": doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content
                        })
                        
                    # Save assistant response to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                    
                    # Render citations expander
                    if sources:
                        with st.expander("🔍 View Retrieved Sources"):
                            for idx, src in enumerate(sources):
                                st.markdown(f"**Source {idx+1}:** `{src['source']}` — Page {src['page']}")
                                st.info(src["content"])
                                
                except Exception as e:
                    st.error(f"Error querying model: {str(e)}")
                    st.warning("Please verify your API limits and vector store configurations.")

# Footer
st.markdown('<div class="custom-footer">DocuSphere AI • Built with Streamlit, LangChain, FAISS, and Google Gemini API</div>', unsafe_allow_html=True)
