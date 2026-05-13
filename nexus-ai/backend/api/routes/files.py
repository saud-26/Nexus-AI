import os
import shutil
from typing import List
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
from loguru import logger

from backend.config import get_settings
from backend.agents.file_agent import analyze_file
from backend.agents.data_analyst import analyze_data
from backend.analytics.data_engine import business_chart, load_file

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
                
            suffix = Path(file.filename).suffix.lower()
            if suffix in {".csv", ".xlsx", ".xls"}:
                analysis = analyze_data(str(file_path))
                analysis["business_chart"] = business_chart(load_file(str(file_path)))
                analysis_type = "data"
                insights = analysis.get("insights", [])
            else:
                analysis = analyze_file(str(file_path))
                analysis_type = "document"
                insights = analysis.get("key_topics", [])
            
            # Save Metadata to DB
            file_id = str(uuid.uuid4())
            file_record = {
                "file_id": file_id,
                "filename": file.filename,
                "file_type": suffix.lstrip("."),
                "path": str(file_path),
                "size_bytes": os.path.getsize(file_path),
                "summary": analysis.get("summary", ""),
                "insights": insights,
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
                "analysis_type": analysis_type,
                "doc_id": file_id,
                "path": str(file_path),
                "analysis": analysis,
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
