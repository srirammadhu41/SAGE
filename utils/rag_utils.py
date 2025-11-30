from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import os

def load_documents(file_path):
    """
    Loads documents from a file path.
    Currently supports PDF files.
    """
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return documents
    except Exception as e:
        raise RuntimeError(f"Failed to load documents: {e}")

def get_text_chunks(documents):
    """
    Splits documents into text chunks.
    """
    try:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        return chunks
    except Exception as e:
        raise RuntimeError(f"Failed to split documents: {e}")

def create_vector_store(chunks, embeddings):
    """
    Creates a FAISS vector store from text chunks and embeddings.
    """
    try:
        vector_store = FAISS.from_documents(chunks, embeddings)
        return vector_store
    except Exception as e:
        raise RuntimeError(f"Failed to create vector store: {e}")

def get_retriever(vector_store):
    """
    Gets a retriever from the vector store.
    """
    try:
        return vector_store.as_retriever()
    except Exception as e:
        raise RuntimeError(f"Failed to get retriever: {e}")
