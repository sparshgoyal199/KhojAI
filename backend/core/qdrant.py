import os
from dotenv import load_dotenv
from qdrant_client import AsyncQdrantClient

load_dotenv()

client = AsyncQdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    timeout=60,
    cloud_inference=True
)
