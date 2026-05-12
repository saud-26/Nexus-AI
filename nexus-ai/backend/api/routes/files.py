import os
import shutil
from typing import List
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
from loguru import logger

from backend.config import get_settings
from backend.agents.file_agent import analyze_file

import uuid
from datetime import datetime
from backend.models.db import SessionLocal, UploadedFile, sync_to_supabase

settings = get_settings()
router = APIRouter(prefix="/files", tags=["files"])

@router.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """
    Upload one or more files to the system, ingesting them into long-term memory.
    """
    results = []
    
    for file in files:
        try:
            # Save file to uploads directory
            file_path = Path(settings.UPLOAD_DIR) / file.filename
            
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
                
            # Process and embed into ChromaDB
            analysis = analyze_file(str(file_path))
            
            # Save Metadata to DB
            file_id = str(uuid.uuid4())
            file_record = {
                "file_id": file_id,
                "filename": file.filename,
                "file_type": Path(file.filename).suffix.lstrip("."),
                "path": str(file_path),
                "size_bytes": os.path.getsize(file_path),
                "summary": analysis.get("summary", ""),
                "insights": analysis.get("key_topics", []),
                "created_at": datetime.utcnow()
            }

            with SessionLocal() as db:
                db.add(UploadedFile(**file_record))
                db.commit()
            
            # Sync to Supabase
            sync_to_supabase("uploaded_files", file_record)
            
            results.append({
                "filename": file.filename,
                "status": "success",
                "doc_id": file_id,
                "path": str(file_path)
            })
            logger.info(f"Successfully processed uploaded file: {file.filename}")
            
        except Exception as e:
            logger.error(f"Failed to process file {file.filename}: {e}")
            results.append({
                "filename": file.filename,
                "status": "error",
                "error": str(e)
            })
            
    return {"results": results}

@router.get("/")
async def list_files():
    """List all uploaded files."""
    try:
        files = os.listdir(settings.UPLOAD_DIR)
        return {"files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
