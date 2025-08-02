# main.py
from typing import List
from fastapi import FastAPI, File, UploadFile
from ingestion import load_and_chunk
from retriever import store_chunks, retrieve_relevant
from llm import query_llm
from database import SessionLocal, DocumentMetadata
from datetime import datetime

# Keep a metadata list in memory or store in DB/json
DOCUMENT_METADATA = []

import asyncio
from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor(max_workers=4) 
import os
os.makedirs("./tmp", exist_ok=True)


app = FastAPI()

def save_metadata(file_name, file_size_kb, num_chunks, status):
    db = SessionLocal()
    metadata_entry = DocumentMetadata(
        file_name=file_name,
        file_size_kb=file_size_kb,
        num_chunks=num_chunks,
        status=status
    )
    db.add(metadata_entry)
    db.commit()
    db.refresh(metadata_entry)
    db.close()
    return metadata_entry

# Async function to process a single file
async def process_file(file: UploadFile):
    db = SessionLocal()
    try:
        path = f"./tmp/{file.filename}"
        print(f"Saving file to {path}")

        # Save file asynchronously
        content = await file.read()
        with open(path, "wb") as f:
            f.write(content)

        print(f"{file.filename} saved, loading chunks...")
        # Offload blocking PDF chunking to thread pool
        loop = asyncio.get_event_loop()
        chunks = await loop.run_in_executor(executor, load_and_chunk, path)
        status = "processed" if chunks else "skipped: no content"
        
    
        metadata_entry = save_metadata(
        file_name=file.filename,
        file_size_kb=len(content) // 1024,
        num_chunks=len(chunks),
        status=status
        )   
        
        db.add(metadata_entry)
        db.commit()
        db.refresh(metadata_entry) 
        
        
        
        if not chunks:
            print(f"⚠️ Skipping {file.filename}: No chunks found")
            return {"file": file.filename, "status": "skipped: no content"}

        print(f"Storing chunks for {file.filename}...")
        # Offload embeddings/storage to thread pool
        result = await loop.run_in_executor(executor, store_chunks, chunks)
        if not result:
            metadata_entry.status = "skipped: no embeddings"
            db.commit()
            return {"file": file.filename, "status": "skipped: no embeddings"}
           
        
            
        # Update status as processed
        metadata_entry.status = "processed"
        db.commit()
        return {"file": file.filename, "status": "processed"}
    except Exception as e:
        error_status = f"error: {str(e)}"
        db.add(DocumentMetadata(
            file_name=file.filename,
            file_size_kb=0,
            num_chunks=0,
            status=error_status
        ))
        db.commit()
        return {"file": file.filename, "status": error_status}
    finally:
        db.close()
       

@app.post("/upload/")
async def upload(files: List[UploadFile] = File(...)):
    if len(files) > 20:
        return {"error": "You can upload a maximum of 20 documents."}

    # Process all files concurrently
    results = await asyncio.gather(*(process_file(file) for file in files))

    return {"msg": f"{len(results)} document(s) processed.", "details": results}



from pydantic import BaseModel

class QueryInput(BaseModel):
    question: str

@app.post("/query/")
async def query(input: QueryInput):
    context = retrieve_relevant(input.question)
    prompt = f"Answer the question based on the context:\n{context}\n\nQ: {input.question}"
    answer = query_llm(prompt,context)
    return {"answer": answer}


@app.get("/metadata/")
async def get_metadata():
    db = SessionLocal()
    docs = db.query(DocumentMetadata).all()
    db.close()
    return {
        "documents": [
            {
                "id": doc.id,
                "file_name": doc.file_name,
                "file_size_kb": doc.file_size_kb,
                "upload_date": doc.upload_date.isoformat(),
                "num_chunks": doc.num_chunks,
                "status": doc.status
            }
            for doc in docs
        ]
    }

import inspect
from fastapi.routing import APIRoute

@app.get("/")
async def root():
    return {"msg": "Server is running"}
