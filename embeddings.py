from sentence_transformers import SentenceTransformer
from typing import List

# Global variable to store the model instance (Singleton pattern)
_model = None

def get_model():
    """
    Loads the SentenceTransformer model if not already loaded.
    Uses 'all-MiniLM-L6-v2' for a good balance of speed and performance.
    """
    global _model
    if _model is None:
        print("Loading embedding model (all-MiniLM-L6-v2)...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model

def get_embeddings(chunks: List[str]) -> List[List[float]]:
    """
    Generates embeddings for a list of text chunks.
    
    Args:
        chunks: A list of text strings.
        
    Returns:
        A list of embedding vectors (list of floats).
    """
    if not chunks:
        return []

    model = get_model()
    # encode returns numpy array, convert to list for easy handling
    embeddings = model.encode(chunks)
    return embeddings.tolist()

if __name__ == "__main__":
    # verification
    sample_chunks = ["This is a test chunk.", "Another chunk for embedding."]
    vectors = get_embeddings(sample_chunks)
    print(f"Generated {len(vectors)} vectors.")
    if vectors:
        print(f"Vector dimension: {len(vectors[0])}")
