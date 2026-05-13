# RA-Project Backend
import os
import logging
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from BackEnd.rag import ingest_pdf, query_rag

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


class QueryResponse(BaseModel):
    answer: str
    query: str


class IngestResponse(BaseModel):
    message: str
    filename: str


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...), force: bool = False):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    ingest_pdf(file_path, force=force)

    return IngestResponse(message="PDF ingested successfully", filename=file.filename)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    answer = query_rag(request.query, top_k=request.top_k)
    return QueryResponse(answer=answer, query=request.query)
