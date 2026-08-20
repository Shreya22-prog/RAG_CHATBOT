# DocuSphere: RAG-based Conversational AI Platform

DocuSphere is a premium Retrieval-Augmented Generation (RAG) platform designed to let you chat with uploaded PDF documents. Built with **Streamlit**, **LangChain**, **FAISS**, and the **Google Gemini API**, DocuSphere implements semantic document chunking, low-latency dense vector search, and context-aware natural language generation.

## 🚀 Key Features

* **Conversational AI with Memory**: Keeps track of prior messages, allowing you to ask follow-up questions contextually.
* **Semantic Document Chunking**: Automatically processes, parses, and splits PDF documents into cohesive chunks using recursive character splitting.
* **Local High-Performance Indexing**: Embeds chunks using Google's generative embeddings and indexes them using a local `FAISS` vector database for fast retrieval.
* **Granular Source Citations**: Shows you the exact document name, page number, and text snippet that was used to answer your question.
* **Sleek & Modern UI**: Built with a responsive dark-mode styled interface, card layouts, active document states, and responsive status indicators.
* **Flexible Credentials**: Load your Google API key automatically via a `.env` file or enter it directly via the interactive sidebar.

---

## 🛠️ Architecture Flow

```mermaid
graph TD
    A[Upload PDFs] --> B[Parse PDF text via PyPDF]
    B --> C[Split Text into Chunks via RecursiveCharacterTextSplitter]
    C --> D[Embed Chunks using GoogleGenerativeAIEmbeddings]
    D --> E[Build Local FAISS Vector Index]
    F[User Query] --> G[Contextualize Question via Chat History]
    G --> H[Retrieve Top-K Context Chunks from FAISS]
    H --> I[Format Prompt with Context & Chat History]
    I --> J[Generate Answer using gemini-1.5-flash]
    J --> K[Render Answer & Citations in Streamlit]
```

---

## 📋 Installation & Setup

### Prerequisites

* Python 3.9 or higher installed.
* A Google Gemini API Key. You can get one for free at [Google AI Studio](https://aistudio.google.com/).

### Setup Instructions

1. **Clone or Navigate to the Directory**:
   Ensure you are in the workspace root directory:
   ```bash
   cd "c:\Users\Shreya Tiwari\OneDrive\Desktop\Rag"
   ```

2. **Create a Virtual Environment**:
   It is recommended to use a virtual environment to manage dependencies:
   ```bash
   python -m venv venv
   ```

3. **Activate the Virtual Environment**:
   * **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   * **Windows (Command Prompt)**:
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   * **Linux/macOS**:
     ```bash
     source venv/bin/activate
     ```

4. **Install Dependencies**:
   Install all the packages listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and fill in your Google API key:
   ```bash
   copy .env.example .env
   ```
   Open the `.env` file and replace `your_gemini_api_key_here` with your actual Google Gemini API Key:
   ```env
   GOOGLE_API_KEY=AIzaSy...
   ```
   *(Alternatively, you can type your key into the Streamlit sidebar input when the app runs.)*

---

## 🏃 Running the Application

Start the Streamlit development server by running:

```bash
streamlit run app.py
```

Once running, open your web browser and navigate to the local URL (usually `http://localhost:8501`).

---

## 🧪 How to Use

1. Enter your **Google Gemini API Key** in the sidebar (if it is not already loaded from `.env`).
2. Upload one or more **PDF files** using the file uploader.
3. Click the **Process Documents** button.
4. Once indexing is complete, ask a question in the chat input at the bottom of the page.
5. Expand the **🔍 View Retrieved Sources** dropdown below any assistant message to see the exact segments and pages referenced to compile the answer!
