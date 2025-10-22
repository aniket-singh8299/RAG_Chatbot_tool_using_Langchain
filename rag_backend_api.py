from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
from dotenv import load_dotenv
import pandas as pd
from pypdf import PdfReader
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_groq import ChatGroq
from langchain_core.documents import Document



load_dotenv()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'csv'}
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB limit

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global caches
retrievers_cache = {}
user_chains = {}


# Step 3: Data Loading and Processing
class DataLoader:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    def load_csv(self, file_path: str) -> List[Document]:
        """Load CSV file with columns: question, answer, metadata"""
        df = pd.read_csv(file_path)
        documents = []
        for _, row in df.iterrows():
            content = f"Question: {row['question']}\nAnswer: {row['answer']}"
            metadata = {k: v for k, v in row.items() if k not in ['question', 'answer']}
            documents.append(Document(page_content=content, metadata=metadata))
        return self.text_splitter.split_documents(documents)


    def load_pdf(self, file_path: str) -> List[Document]:
        """Load PDF with page-wise metadata"""
        reader = PdfReader(file_path)
        documents = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text or not text.strip():
               continue  # Skip blank pages
            metadata = {
                "source": file_path,
                "page": page_num + 1,
                "title": reader.metadata.get("/Title", ""),
                "author": reader.metadata.get("/Author", "")
            }
            docs = self.text_splitter.split_documents([Document(page_content=text, metadata=metadata)])
            documents.extend(docs)
        return documents
    

# Step 4: Initialize Components
class RAGSystem:
    def __init__(self):
        # Initialize Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )
        
        # Initialize Groq LLM
        self.llm = ChatGroq(
            temperature=0.1,
            model_name="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY_PAID")
        )
        
        # # Initialize Memory
       
        self.memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,  # MUST be True to return message objects
                output_key="answer"
        )


    def create_retriever(self, vectordb_name: str):
        """Create or load FAISS vector store with existing index check"""

        index_path=vectordb_name

        # Check if vector store already exists
        if self._faiss_index_exists(index_path):
            print(f"Loading existing FAISS index from {index_path}")
            # return FAISS.load_local(
            #     folder_path=index_path,
            #     embeddings=self.embeddings,
            #     allow_dangerous_deserialization=True
            # ).as_retriever(search_kwargs={"k": 1})
        
            return FAISS.load_local(
                folder_path=index_path,
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True
            ).as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": 2,
                "score_threshold": 0.10  # Adjust based on your embeddings
            }
        )
        
   

    def _faiss_index_exists(self, index_path: str) -> bool:
        """Check if FAISS index files exist"""
        required_files = ["index.faiss", "index.pkl"]
        return all(os.path.exists(os.path.join(index_path, f)) for f in required_files)

    def create_chain(self, retriever):
        """Create conversation chain with properly formatted chat history"""
        # Define the custom prompt template
        custom_prompt = ChatPromptTemplate.from_messages([
        ("system", """\
        You are an expert assistant powered by Retrieval-Augmented Generation. Follow these rules:
        1. Use only the provided context to answer.
        2. Maintain conversation history coherence.
        3. If unsure or don't know the answer from context, just say "I don't have that information."
        
        4. For greetings, respond with a friendly message in short. 
        5. For abusive or inappropriate queries, respond with a neutral message like "Please be respectful."
         
        Note : you are restricted to provide answer from below given context only, if you are unable to find the answer from retrieved context, simply say "I don't have that information.".
        
        Context: {context}"""),
        
        # Placeholder for the chat history variable
        MessagesPlaceholder(variable_name="chat_history"),
        
        # Human's question
        ("human", "{question}"),
    ])
# 4. If document is pdf, then always include the source document name and page number in your answer using this format: [Source: filename.pdf (Page number X)].
        # Create conversation chain with proper history handling
        return ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            combine_docs_chain_kwargs={
                "prompt": custom_prompt,
                "document_prompt": PromptTemplate(
                    input_variables=["page_content"],
                    template="Content: {page_content}"
                )
            },
            # Add these critical parameters
            return_source_documents=True,
            output_key="answer",
            chain_type="stuff",
            get_chat_history=lambda h: h,  # Preserve message objects
            verbose=True
        )

def _format_sources(source_documents):
    """Format source documents into readable string"""
    unique_sources = {}
    for doc in source_documents:
        source = doc.metadata.get('source', 'Unknown document')
        page = doc.metadata.get('page', 'N/A')
        if source not in unique_sources:
            unique_sources[source] = set()
        # Convert page to string immediately
        unique_sources[source].add(str(page))

    formatted = []
    for source, pages in unique_sources.items():
        # Handle numerical sorting for page numbers
        
        try:
            sorted_pages = sorted(pages, key=lambda x: int(x) if x.isdigit() else float('inf'))
        except:
            sorted_pages = sorted(pages)
        
        # Join as strings
        page_str = ", ".join(sorted_pages)
        formatted.append(f"{os.path.basename(source)} (Pages: {page_str})")
    
    return "; ".join(formatted)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']



@app.route('/')
def index():
    return jsonify({"message": "RAG Chatbot API is running."}), 200

@app.route('/create_vectordb', methods=['POST'])
def create_vector_db():
    

        if 'file' not in request.files:
            return jsonify({"error": "No file part"}), 400
    
        files = request.files.getlist('file')
        vectordb_name=request.form['db_name']

        # Check if 'db_name' is provided in the form data
        if 'db_name' not in request.form:
            return jsonify({"error": "Database name is required"}), 400
        
        pdf_files = [f for f in files if f.filename.endswith('.pdf') and allowed_file(f.filename)]
        csv_files = [f for f in files if f.filename.endswith('.csv') and allowed_file(f.filename)]

        
        
        if len(csv_files) > 1:
            return jsonify({"error": "Only one CSV file is allowed"}), 400
        
        if len(pdf_files) == 0 and len(csv_files) == 0:
            return jsonify({"error": "No valid files selected"}), 400
            
        try:
            
            loader = DataLoader()
            documents = []
            
            for file in pdf_files:
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                documents.extend(loader.load_pdf(file_path))
            
            if csv_files:
                csv_file = csv_files[0]  # Only one CSV file allowed
                filename = secure_filename(csv_file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                csv_file.save(file_path)
                documents.extend(loader.load_csv(file_path))
            
            # Create vector store
            valid_documents = [doc for doc in documents if doc.page_content and isinstance(doc.page_content, str)]

            if not valid_documents:
                return jsonify({"error": "No valid documents with text content to embed."}), 400

            rag_system = RAGSystem()
            vectorstore = FAISS.from_documents(documents, rag_system.embeddings)
            vectorstore.save_local(os.path.join(os.getcwd(), vectordb_name))
            
            return jsonify({
                "message": "Vector database created successfully",
                "vectordb_name": vectordb_name
            }), 200
        
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)
    
        # return jsonify({"error": "File type not allowed"}), 400

@app.route('/query', methods=['POST'])
def handle_query():
    data = request.get_json()
    if not data or 'user_id' not in data or 'vectordb_name' not in data or 'question' not in data:
        return jsonify({"error": "Missing required parameters"}), 400

    user_id = data['user_id']
    vectordb_name = data['vectordb_name']
    question = data['question']

    # Validate vector database exists
    index_path = os.path.join(os.getcwd(), vectordb_name)
    if not RAGSystem()._faiss_index_exists(index_path):
        return jsonify({"error": "Vector database not found, first create database"}), 404

    try:
        # Get or create retriever
        if vectordb_name not in retrievers_cache:
            rag_system = RAGSystem()
            retriever = rag_system.create_retriever(vectordb_name)
            retrievers_cache[vectordb_name] = retriever
        
        # Get or create user chain
        user_key = (user_id, vectordb_name)
        if user_key not in user_chains:
            rag_system = RAGSystem()
         
            chain = rag_system.create_chain(
                retriever=retrievers_cache[vectordb_name],
            
            )
            user_chains[user_key] = chain
        
        # Process query
     
        result = user_chains[user_key].invoke({"question": question})
        
        response = {
            "answer": result.get('answer'),
            "metadata": []
        }

        # Handle sources
        if result.get('source_documents'):
            doc_ext=result['source_documents'][0].metadata['source']
            # filename=doc_ext.filename
            file_extension = os.path.splitext(doc_ext)[1]
       
   
        if result.get('source_documents') and file_extension=='.pdf':
            
            response["metadata"] = _format_sources(result['source_documents'])  
            # response["metadata"]=result['source_documents'][0].metadata['source']  

        elif result.get('source_documents'):
            response["metadata"] = result['source_documents'][0].metadata
        else:
            response["metadata"]=None
        

        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8002, debug=False)

