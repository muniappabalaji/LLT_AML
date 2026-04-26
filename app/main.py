from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.predict import predict_message


BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(
    title="Email Spam Classifier API",
    description="Predict whether an email or message is spam.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float


def render_index(
    request: Request,
    message: str = "",
    result: dict[str, float | str] | None = None,
    error: str | None = None,
) -> HTMLResponse:
    context = {
        "request": request,
        "message": message,
        "result": result,
        "error": error,
    }

    try:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context=context,
        )
    except TypeError:
        return templates.TemplateResponse("index.html", context)


@app.get("/", response_class=HTMLResponse)
def read_root(request: Request) -> HTMLResponse:
    return render_index(request)


@app.get("/predict")
def predict_help() -> dict[str, str]:
    return {
        "message": "Use POST /predict with JSON: {'text': 'your message'}, or open / to use the web UI."
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> dict[str, float | str]:
    try:
        return predict_message(request.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc


@app.post("/predict_form", response_class=HTMLResponse)
def predict_form(request: Request, message: str = Form(...)) -> HTMLResponse:
    try:
        result = predict_message(message)
        error = None
    except (FileNotFoundError, ValueError) as exc:
        result = None
        error = str(exc)
    except Exception:
        result = None
        error = "Prediction failed."

    return render_index(request, message=message, result=result, error=error)
