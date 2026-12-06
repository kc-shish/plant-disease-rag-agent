import os, shutil, tempfile
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile
from langchain_core.messages import HumanMessage
from integration.integrate import app

api = FastAPI()

@api.get("/")
def home():
    return("API system is working")

@api.get("/health")
def health_check():
    return({"status": "ok"}) 


@api.post("/chat")
async def chat(
    session_id: str = Form(...),
    query: str = Form(...),
    image: UploadFile | None = File(None)
    ):

    image_path = None

    if image:
        with tempfile.NamedTemporaryFile(delete = False, suffix=Path(image.filename).suffix or ".jpg") as tmp:
            shutil.copyfileobj(image.file, tmp)
            image_path = tmp.name


    try:
        input_state = {
            "messages": [HumanMessage(content=query)],
            "image_path": image_path
            }
        config = {
            "configurable": {"thread_id": session_id}
        }
        result = await app.ainvoke(input_state, config = config)
    
    finally:
        if image_path:
            os.remove(image_path)
    
    return {
        "session_id": session_id,
        "disease": result.get("disease"),
        "confidence": result.get("confidence"),
        "answer": result.get("response")

    }
