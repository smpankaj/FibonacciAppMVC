
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse

from myfile import myFunc

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent


# Display the HTML page
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


# Serve the JavaScript file
@app.get("/script.js")
def javascript():
    return FileResponse(
        BASE_DIR / "script.js",
        media_type="application/javascript"
    )


# Execute Python function when button is clicked
@app.post("/run-function")
def run_function():
    result = myFunc()
    return {"message": result}
