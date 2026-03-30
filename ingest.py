from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os

DOCS_FOLDER = "docs"
DB_FOLDER = "db"

documents = []

for file in os.listdir(DOCS_FOLDER):
    path = os.path.join(DOCS_FOLDER, file)

    if file.endswith(".pdf"):
        loader = PyPDFLoader(path)
    elif file.endswith(".txt"):
        loader = TextLoader(path, encoding="utf-8")
    elif file.endswith(".md"):
        loader = TextLoader(path, encoding="utf-8")
    elif file.endswith(".docx"):
        loader = Docx2txtLoader(path)
    else:
        continue

    documents.extend(loader.load())

print(f"Loaded {len(documents)} documents")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

try:
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    # Test embedding to ensure it works
    test_embedding = embedding.embed_query("test")
    print(f"Embedding dimension: {len(test_embedding)}")
except Exception as e:
    print(f"Error initializing embeddings: {e}")
    raise

db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory=DB_FOLDER
)

db.persist()

print("Vector database saved to ./db")