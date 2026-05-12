import os
import logging

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

logger = logging.getLogger(__name__)

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
CHROMA_DIR = os.getenv("RAG_CHROMA_DIR", "./chroma_db")
TOP_K = int(os.getenv("RAG_TOP_K", "3"))


def _get_embedding_model():
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def load_pdf(pdf_path: str) -> list:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    logger.info("Loaded %d pages from %s", len(documents), pdf_path)
    return documents


def chunk_documents(documents: list, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split into %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)
    return chunks


def store_chunks(chunks: list, persist_directory: str = CHROMA_DIR) -> Chroma:
    embedding_model = _get_embedding_model()
    vector_store = Chroma.from_documents(
        chunks,
        embedding_model,
        persist_directory=persist_directory,
    )
    logger.info("Stored %d chunks in %s", len(chunks), persist_directory)
    return vector_store


def get_vector_store(persist_directory: str = CHROMA_DIR) -> Chroma:
    embedding_model = _get_embedding_model()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
    )


def retrieve_chunks(query: str, top_k: int = TOP_K, persist_directory: str = CHROMA_DIR) -> list:
    vector_store = get_vector_store(persist_directory)
    results = vector_store.similarity_search(query, k=top_k)
    logger.info("Retrieved %d chunks for query: %s", len(results), query[:80])
    return results


def generate_answer(query: str, chunks: list, model: str = LLM_MODEL) -> str:
    context = "\n\n".join(chunk.page_content for chunk in chunks)
    llm = ChatOpenAI(model=model, temperature=0)
    response = llm.invoke([
        ("system", f"Use the following context to answer the question:\n\n{context}"),
        ("user", query),
    ])
    return response.content


def ingest_pdf(pdf_path: str, persist_directory: str = CHROMA_DIR, force: bool = False) -> Chroma:
    if not force and os.path.exists(persist_directory):
        vector_store = get_vector_store(persist_directory)
        count = vector_store._collection.count()
        if count > 0:
            logger.info("Vector store already has %d documents, skipping ingestion. Use force=True to re-ingest.", count)
            return vector_store
    documents = load_pdf(pdf_path)
    chunks = chunk_documents(documents)
    return store_chunks(chunks, persist_directory)


def query_rag(query: str, persist_directory: str = CHROMA_DIR, top_k: int = TOP_K) -> str:
    chunks = retrieve_chunks(query, top_k, persist_directory)
    if not chunks:
        return "No relevant information found."
    return generate_answer(query, chunks)

