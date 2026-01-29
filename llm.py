from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from typing import List

# Global variables for model and tokenizer (Singleton pattern)
_model = None
_tokenizer = None

def get_llm():
    """
    Loads the FLAN-T5 model and tokenizer if not already loaded.
    Uses 'google/flan-t5-small' for lightweight local inference.
    """
    global _model, _tokenizer
    if _model is None:
        print("Loading LLM (google/flan-t5-small)...")
        model_name = "google/flan-t5-small"
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return _model, _tokenizer

def generate_answer(question: str, contexts: List[str]) -> str:
    """
    Generates an answer based on the question and retrieved context.
    
    Args:
        question: The user's question.
        contexts: A list of relevant text chunks.
        
    Returns:
        The generated answer as a string.
    """
    if not contexts:
        return "The answer is not found in the document."

    model, tokenizer = get_llm()
    
    # Combine contexts
    combined_context = "\n".join(contexts)
    
    # Construct strictly grounded prompt
    prompt = f"""Context:
{combined_context}

Question: {question}

Instructions:
Answer the question using only the context above.
If the answer is not present, say "The answer is not found in the document."
"""

    # Tokenize and generate
    inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
    outputs = model.generate(inputs.input_ids, max_length=200, num_beams=2, early_stopping=True)
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

if __name__ == "__main__":
    # verification
    print("Testing LLM generation...")
    test_context = ["The capital of France is Paris.", "Paris is known for the Eiffel Tower."]
    test_question = "What is the capital of France?"
    
    print(f"Context: {test_context}")
    print(f"Question: {test_question}")
    
    answer = generate_answer(test_question, test_context)
    print(f"Answer: {answer}")
    
    # Test negative case
    test_question_2 = "What is the capital of Mars?"
    print(f"\nQuestion: {test_question_2}")
    answer_2 = generate_answer(test_question_2, test_context)
    print(f"Answer: {answer_2}")
