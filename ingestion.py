import os

def process_document(file_path: str):
    print(f"Starting background processing for: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return

    file_size = os.path.getsize(file_path)
    filename = os.path.basename(file_path)
    _, file_extension = os.path.splitext(filename)

    print(f"File Name: {filename}")
    print(f"File Type: {file_extension}")
    print(f"File Size: {file_size} bytes")
    
    # Placeholder for text extraction
    print("Text extraction: (Not implemented yet)")
    
    print("Background processing complete.")
