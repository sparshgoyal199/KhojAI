from typing import Optional
from pydantic import BaseModel

class QueryRequest(BaseModel):
    guest_name: Optional[str] = None
    query: str
