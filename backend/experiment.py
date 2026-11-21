import time
import asyncio
from fastapi import FastAPI

app = FastAPI()

def cpu_work():
    s = 0
    for i in range(80_000_000_0):   # ~4-6 sec, machine pe depend karta hai
        s += i
    return s

@app.get("/ping")
async def ping():
    time.sleep(2)
    return {"ok": True}

@app.get("/blocking")
async def blocking():
    t = time.time()
    cpu_work()                               # seedha event loop thread pe
    return {"took": round(time.time() - t, 2)}

@app.get("/threaded")
async def threaded():
    t = time.time()
    await asyncio.to_thread(cpu_work)        # worker thread pe
    return {"took": round(time.time() - t, 2)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("experiment:app", host="127.0.0.1", port=8001, reload=True)