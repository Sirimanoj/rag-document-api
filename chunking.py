from typing import List

def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> List[str]:
    """
    Splits text into overlapping chunks based on word count.

    Args:
        text: The raw input text string.
        chunk_size: The number of words per chunk.
        overlap: The number of overlapping words between chunks to preserve context.

    Returns:
        A list of text chunks.
    
    Explanation:
        We use word-based chunking here for simplicity and speed. 
        While token-based chunking is more precise for LLM context windows, 
        word-based is a reasonable approximation where 1 word is roughly 0.75 to 1.3 tokens.
        The overlap ensures that semantic context isn't lost at the boundaries of chunks.
    """
    if not text:
        return []

    words = text.split()
    chunks = []
    
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words)
        chunks.append(chunk_str)
        
        # If we reached the end, break
        if end >= len(words):
            break
            
        # Move the start forward, respecting the overlap
        start += (chunk_size - overlap)
        
    return chunks

if __name__ == "__main__":
    # verification
    sample_text = "word " * 1000
    result = chunk_text(sample_text, chunk_size=200, overlap=50)
    print(f"Total chunks: {len(result)}")
    print(f"First chunk length (words): {len(result[0].split())}")
    if len(result) > 1:
         print(f"Second chunk length (words): {len(result[1].split())}")
    
