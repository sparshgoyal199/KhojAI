from dotenv import load_dotenv
import os
load_dotenv()

SUPABASE_KEY = os.getenv("SUPABASE_KEY")
print(SUPABASE_KEY)