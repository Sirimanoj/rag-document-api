from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from schemas import QueryRequest
import os
import shutil
from ingestion import process_document

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/upload")
def upload_document(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    filename = file.filename
    if not (filename.endswith(".txt") or filename.endswith(".pdf")):
        raise HTTPException(status_code=400, detail="File type not supported. Only .txt and .pdf allowed.")
    
    # Save the file locally
    file_path = os.path.join(UPLOAD_DIR, filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Trigger background task
    background_tasks.add_task(process_document, file_path)
    
    return {"message": "Document received. Processing started."}

@app.post("/query")
def query_document(request: QueryRequest):
    return {"message": "Answer generation not implemented yet"}
