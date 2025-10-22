# 🚀 Flask RAG Chatbot API  

A **Retrieval-Augmented Generation (RAG)** powered **Flask API** that allows users to upload their own **PDFs or CSV files**, build a **FAISS vector database**, and query it using **Groq LLM** and **Hugging Face embeddings** — enabling context-aware AI answers based on your documents.

---

## 🌟 Key Highlights  

✅ **Document Support:** Upload both **PDF** and **CSV** files.  
✅ **Vector Search:** Uses **FAISS** for fast similarity retrieval.  
✅ **AI-Powered Answers:** Combines **Groq LLM** with **document retrieval** for context-based Q&A.  
✅ **Plug-and-Play API:** Just upload, query, and get intelligent responses instantly.  

---

## ⚙️ Installation Guide  

### 1. Clone the Repository  
```bash
git clone <repo-url>
cd <repo-directory>
```

### 2. Set Up Virtual Environment  
```bash
python -m venv venv
# Activate it
source venv/bin/activate     # macOS/Linux
venv\Scripts\activate        # Windows
```

### 3. Install Dependencies  
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables  
Create a `.env` file in the project root and add:  
```
GROQ_API_KEY_PAID=<your_api_key>
```

---

## 🚀 Running the Server  

Start the Flask app with:  
```bash
python rag_backend_api.py
```

Once running, the API will be live at:  
📍 **http://127.0.0.1:5000/**

---

## 🔗 API Endpoints  

### 🧱 1. Create Vector Database  
**Endpoint:** `/create_vectordb`  
**Method:** `POST`  
**Purpose:** Upload files (PDF/CSV) and create a vectorized FAISS database.  

#### 🧩 Request
- **Headers:** `Content-Type: multipart/form-data`
- **Body (form-data):**
  | Key | Type | Description |
  |-----|------|--------------|
  | `file` | File | Upload one or more documents (PDF/CSV) |
  | `db_name` | String | Name of the database to create |

#### 📤 Example Response
```json
{
  "message": "Vector database created successfully",
  "vectordb_name": "knowledge_docs"
}
```

---

### 💬 2. Query the Vector Database  
**Endpoint:** `/query`  
**Method:** `POST`  
**Purpose:** Ask a question to your custom database and get AI-generated answers.  

#### 🧩 Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  ```json
  {
    "user_id": "user123",
    "vectordb_name": "knowledge_docs",
    "question": "What are the company policies?"
  }
  ```

#### 📤 Example Response
```json
{
  "answer": "According to the uploaded document, employees can avail 12 casual leaves per year.",
  "metadata": "Source: company_policy.pdf, Page: 3"
}
```

---

## 📘 Usage Flow  

1. **Upload** your PDFs/CSVs to `/create_vectordb`.  
2. System extracts and chunks text → converts into embeddings.  
3. **FAISS** stores those embeddings for similarity search.  
4. When you call `/query`, it retrieves the most relevant chunks.  
5. These chunks are passed to **Groq LLM**, which forms a context-based answer.  
6. You get a detailed, document-aware response.

---

## ⚠️ Important Notes  

⚡ Only **one CSV file** allowed per upload request.  
⚡ Maximum upload limit: **200 MB**.  
⚡ When querying PDFs, response includes **source file name and page number**.  
⚡ For best results, ensure clean, text-based PDFs (not scanned images).  

---

## 📁 Project Structure  

| File/Folder | Description |
|--------------|-------------|
| `rag_backend_api.py` | Flask backend containing API logic |
| `requirements.txt` | Python dependencies |
| `.env` | Environment variables (API keys) |
| `CSV_dataset/` | Folder for CSV document uploads |
| `PDF_dataset/` | Folder for PDF uploads |
| `RnD_chatbottool.ipynb` | Experimental notebook for R&D |
| `faiss_store/` | Directory where FAISS vector DBs are stored |

---

## 💡 Example Use Cases  

- 🏢 **Company Policy Chatbot** → Upload HR policies & query them.  
- 🎓 **Academic Research Assistant** → Upload papers & summarize findings.  
- 🧾 **Data QA Tool** → Upload CSV records and get AI insights.  
- 📚 **Knowledge Base Bot** → Convert manuals or docs into searchable assistants.  

---

## 🧠 Tech Stack  

| Component | Technology Used |
|------------|----------------|
| Backend | Flask |
| Vector Storage | FAISS |
| Embeddings | Hugging Face models |
| Language Model | Groq LLM |
| Environment Config | dotenv |
| File Parsing | PyPDF2, pandas |

---


