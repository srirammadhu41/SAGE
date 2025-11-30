from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedding_model(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """
    Initializes and returns a HuggingFace embedding model.
    """
    try:
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        return embeddings
    except Exception as e:
        raise RuntimeError(f"Failed to initialize embedding model: {e}")
