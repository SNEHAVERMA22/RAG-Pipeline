# ingestion.py
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

import fitz

def is_valid_pdf(file_path, max_pages=1000):
    doc = fitz.open(file_path)
    return len(doc) <= max_pages


def load_and_chunk(file_path, chunk_size=1000,chunk_overlap=100):
    if not is_valid_pdf(file_path):
        raise ValueError("PDF exceeds 1000-page limit")
    loader = PyMuPDFLoader(file_path)
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    return chunks


