from datetime import datetime
from typing import Optional
from uuid import UUID
from pydantic import BaseModel

class ShareResponse(BaseModel):
    share_token: UUID
    share_url: str

class PdfListItem(BaseModel):
    id: str
    filename: str
    upload_date: datetime
    summary: Optional[str] = None

class PdfDetail(BaseModel):
    id: str
    filename: str
    upload_date: datetime
    summary: Optional[str] = None
    file_url: Optional[str] = None
    share_token: Optional[UUID] = None

class SharedPdfDetail(BaseModel):
    id: str
    filename: str
    upload_date: datetime
    summary: Optional[str] = None
    file_url: Optional[str] = None
