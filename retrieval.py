from typing import List
from embeddings import get_embeddings
from vector_store import VectorStore

def retrieve_context(query: str, k: int = 3) -> List[str]:
    """
    Retrieves the most relevant text chunks for a given query.
    
    Args:
        query: The user's question.
        k: The number of chunks to retrieve (default: 3).
           We choose 3 to provide enough context for the LLM without exceeding token limits
           or introducing too much noise.
        
    Returns:
        A list of relevant text chunks.
    """
    if not query:
        return []

    print(f"Retrieving context for query: '{query}'")
    
    # 1. Generate embedding for the query
    # get_embeddings expects a list, so we wrap the query
    query_vectors = get_embeddings([query])
    query_vector = query_vectors[0]
    
    # 2. Initialize Vector Store (loads existing index)
    store = VectorStore()
    
    # 3. Search for nearest neighbors
    results = store.search(query_vector, k=k)
    
    # 4. Extract and return just the text chunks
    # results is a list of (text, distance) tuples
    context_chunks = [text for text, dist in results]
    
    return context_chunks

if __name__ == "__main__":
    # verification
    test_query = "test"
    chunks = retrieve_context(test_query)
    print(f"Retrieved {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        print(f"{i+1}. {chunk[:50]}...")
