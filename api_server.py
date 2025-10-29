import uvicorn
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_logic import create_rag_chain

# --- CONFIGURATION ---
PDF_STORAGE_DIR = "uploaded_pdfs"
os.makedirs(PDF_STORAGE_DIR, exist_ok=True)

# --- GLOBAL STATE ---
qa_chain = None

# --- FASTAPI APP ---
app = FastAPI(title="Groq RAG Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # adjust later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- MODELS ---
class Query(BaseModel):
    question: str


# --- ENDPOINTS ---

@app.get("/status")
async def status():
    """Returns backend health and RAG readiness."""
    return {"status": "ok", "rag_initialized": qa_chain is not None}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Handles PDF upload and initializes RAG chain."""
    global qa_chain

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    PDF_STORAGE_PATH = os.path.join(PDF_STORAGE_DIR, file.filename)

    try:
        # Save uploaded PDF
        with open(PDF_STORAGE_PATH, "wb") as f:
            f.write(await file.read())

        # Initialize RAG chain (synchronous — ensures frontend waits for completion)
        print(f"Indexing PDF: {file.filename}...")
        qa_chain = create_rag_chain(PDF_STORAGE_PATH)
        print("✅ Indexing complete. RAG chain ready.")

        # Return final success
        return {
            "message": f"Document '{file.filename}' uploaded and indexed successfully!",
            "filename": file.filename,
            "status": "indexed"
        }

    except Exception as e:
        print(f"❌ Error during PDF upload or indexing: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {e}")


@app.post("/ask")
async def ask_question(query: Query):
    """Handles user questions."""
    global qa_chain

    if qa_chain is None:
        raise HTTPException(status_code=400, detail="No PDF uploaded yet. Please upload one first.")

    try:
        result = qa_chain.invoke({"query": query.question})
        answer_text = result.get("result", "No answer returned.")
        return {"answer": answer_text}
    except Exception as e:
        print(f"❌ Error answering question: {e}")
        raise HTTPException(status_code=500, detail=f"Error during query: {e}")


# --- RUN SERVER ---
if __name__ == "__main__":
    print("🚀 RAG Server starting. Ensure GROQ_API_KEY is set.")
    uvicorn.run(app, host="0.0.0.0", port=8000)


# fastAPI if a framework and uvicorn is a web server on which fastAPI apps run just like express and nodejs
# we use fastAPI to create our apps which then run on uvicorn server on the port set by the 

#qa_chain is a variable that holds the RAG chain instance created after a PDF is uploaded and indexed, or basically the RAG pipeline