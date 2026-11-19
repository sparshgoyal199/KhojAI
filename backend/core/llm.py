import os
from dotenv import load_dotenv
from groq import AsyncGroq
from langchain_groq import ChatGroq

load_dotenv()

groq_client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    reasoning_effort="low"
)
