import faiss
import pickle
import numpy as np
import os
from typing import List, Tuple

# Constants
INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "chunks_metadata.pkl"
VECTOR_DIMENSION = 384  # Matches all-MiniLM-L6-v2

class VectorStore:
    def __init__(self):
        self.index = None
        self.chunks = []
        self.load_index()

    def load_index(self):
        """Loads the FAISS index and metadata from disk if they exist, else creates new."""
        if os.path.exists(INDEX_FILE) and os.path.exists(METADATA_FILE):
            print("Loading existing FAISS index and metadata...")
            self.index = faiss.read_index(INDEX_FILE)
            with open(METADATA_FILE, "rb") as f:
                self.chunks = pickle.load(f)
        else:
            print("Creating new FAISS index...")
            self.index = faiss.IndexFlatL2(VECTOR_DIMENSION)
            self.chunks = []

    def save_index(self):
        """Persists the FAISS index and metadata to disk."""
        faiss.write_index(self.index, INDEX_FILE)
        with open(METADATA_FILE, "wb") as f:
            pickle.dump(self.chunks, f)
        print("Index and metadata saved to disk.")

    def add_documents(self, embeddings: List[List[float]], chunks: List[str]):
        """
        Adds embeddings and corresponding text chunks to the store.
        
        Args:
            embeddings: List of embedding vectors.
            chunks: List of text strings corresponding to embeddings.
        """
        if not embeddings:
            return

        # Convert to numpy array for FAISS
        vectors = np.array(embeddings).astype('float32')
        
        # Add to FAISS index
        self.index.add(vectors)
        
        # Extend metadata list
        self.chunks.extend(chunks)
        
        # Save updates
        self.save_index()
        print(f"Added {len(chunks)} documents to the store.")

    def search(self, query_vector: List[float], k: int = 3) -> List[Tuple[str, float]]:
        """
        Searches for the most similar chunks.
        
        Args:
            query_vector: The query embedding vector.
            k: Number of results to return.
            
        Returns:
            List of tuples (chunk_text, distance).
        """
        if self.index.ntotal == 0:
            return []

        # Convert query to numpy array, reshape to (1, dimension)
        query_np = np.array([query_vector]).astype('float32')
        
        # Search FAISS
        distances, indices = self.index.search(query_np, k)
        
        results = []
        for i in range(k):
            idx = indices[0][i]
            dist = distances[0][i]
            if idx != -1 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
                
        return results

if __name__ == "__main__":
    # Test logic
    print("Testing VectorStore...")
    store = VectorStore()
    
    # Dummy data
    dummy_embedding = [0.1] * 384
    dummy_chunk = "This is a test chunk."
    
    store.add_documents([dummy_embedding], [dummy_chunk])
    
    # Search
    results = store.search(dummy_embedding, k=1)
    print(f"Search results: {results}") 
