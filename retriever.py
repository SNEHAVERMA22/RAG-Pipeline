# retriever.py

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Use Sentence-Transformers for embedding
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
PERSIST_DIR = "chroma_db"

BATCH_SIZE = 32  # tune for your CPU performance

def store_chunks(chunks, persist_directory=PERSIST_DIR):
    if not chunks:
        print("⚠️ No chunks to store.")
        return False
    
    # Filter empty chunks
    valid_chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    if not valid_chunks:
        print("⚠️ All chunks are empty after filtering.")
        return False

    # Prepare texts
    texts = [chunk.page_content for chunk in valid_chunks]
    all_embeddings = []

    print(f"🔹 Generating embeddings in batches of {BATCH_SIZE} ...")
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        vectors = embeddings.embed_documents(batch)

        if not vectors or len(vectors) == 0:
            print(f"⚠️ Skipping batch {i//BATCH_SIZE}: No embeddings generated.")
            continue
        
        all_embeddings.extend(vectors)

    if not all_embeddings:
        print("⚠️ No embeddings generated for this document.")
        return False

    # Store chunks in Chroma
    vectorstore = Chroma.from_documents(
        documents=valid_chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectorstore.persist()
    print(f"✅ Stored {len(valid_chunks)} chunks in Chroma")
    return vectorstore



def retrieve_relevant(query, k=3, persist_directory=PERSIST_DIR):
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=persist_directory
    )
    docs = vectorstore.similarity_search(query, k=k)
    return [doc.page_content for doc in docs]  # Return only text content

print("Retriever module loaded successfully.")
