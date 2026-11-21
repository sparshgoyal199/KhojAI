import os
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver # Because checkpointer needs direct connection
import psycopg
from psycopg_pool import AsyncConnectionPool

load_dotenv()

DB_URI = os.getenv("SUPABASE_DB_URI")

pool = AsyncConnectionPool(conninfo=DB_URI, min_size=2, max_size=10, open=False)

checkpointer: AsyncPostgresSaver | None = None

def run_checkpointer_migrations():
    with psycopg.connect(DB_URI, autocommit=True) as conn:
        PostgresSaver(conn).setup()

async def init_checkpointer():
    global checkpointer
    await pool.open()
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    return checkpointer