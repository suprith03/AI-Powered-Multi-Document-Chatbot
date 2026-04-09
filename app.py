from fastapi import FastAPI, UploadFile, File
import shutil
import os

from utils.pdf_loader import load_pdf
from utils.embeddings import create_vector_store
from utils.rag_pipeline import build_qa_chain

app = FastAPI()

vectorstore = None
qa_chain = None

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/upload/")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    docs = load_pdf(file_path)

    global vectorstore, qa_chain
    vectorstore = create_vector_store(docs)
    qa_chain = build_qa_chain(vectorstore)

    return {"message": "File processed successfully"}

@app.post("/ask/")
async def ask_question(question: str):
    if not qa_chain:
        return {"error": "Upload a document first"}

    result = qa_chain.run(question)
    return {"answer": result}