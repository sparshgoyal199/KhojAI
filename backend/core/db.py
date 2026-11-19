import os
from dotenv import load_dotenv
from supabase import AsyncClient, acreate_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase_client: AsyncClient | None = None

async def init_supabase_client():
    global supabase_client
    supabase_client = await acreate_client(SUPABASE_URL, SUPABASE_KEY)
    return supabase_client
