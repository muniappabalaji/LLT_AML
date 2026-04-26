from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pickle
import os

app = FastAPI()

# Templates
templates = Jinja2Templates(directory="app/templates")

# Load model & vectorizer
model_path = "app/models/model.pkl"
vectorizer_path = "app/models/vectorizer.pkl"

model = None
vectorizer = None

if os.path.exists(model_path) and os.path.exists(vectorizer_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)


# Home page
@app.get("/", response_class=HTMLResponse)
def read_root(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "prediction": None}
    )


# Prediction endpoint
@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, message: str = Form(...)):
    if model is None or vectorizer is None:
        prediction = "Model not loaded"
    else:
        data = vectorizer.transform([message])
        result = model.predict(data)[0]
        prediction = "Spam" if result == 1 else "Not Spam"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": prediction,
            "message": message
        }
    )