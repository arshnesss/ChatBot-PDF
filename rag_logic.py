import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

# ✅ Universal RetrievalQA import that works across all LangChain versions
try:
    from langchain.chains import RetrievalQA
except ImportError:
    try:
        from langchain.chains.retrieval_qa.base import RetrievalQA
    except ImportError:
        from langchain_community.chains import RetrievalQA


# ✅ Embedding & LLM setup
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatGroq(model_name="llama-3.1-8b-instant")



def create_rag_chain(pdf_path: str):
    """Initializes and returns the complete RAG RetrievalQA chain."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)

    vector_store = FAISS.from_documents(chunks, embedding_model)

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
    )

    return qa_chain


qa_chain = None


# What this page does basically,

# When a PDF is uploaded, this code:
# Loads the PDF
# Splits it into smaller chunks (for better AI retrieval)
# Converts each chunk into numerical embeddings
# Stores those embeddings in a vector database (FAISS)
# Creates a RAG pipeline that:
# Finds the top relevant chunks for a question
# Sends them + the question to an LLM (Groq + Llama 3.1)
# Returns a context-aware answer


loader here is an instance (object) of the PyPDFLoader class
documents becomes a list of Document objects, where each page of the PDF becomes one Document. 
vector_store is an instance of the database that holds the embeddings for all the text chunks created from the PDF.