from datetime import datetime
from typing import Optional
from pydantic import BaseModel

class QueryResponse(BaseModel):
    answer: str

class UploadResponse(BaseModel):
    id: str
    filename: str
    summary: Optional[str] = None
    upload_date: datetime
