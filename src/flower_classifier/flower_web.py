"""FastAPI web app: upload a flower photo and get the predicted flower."""
import base64
from functools import lru_cache
from html import escape

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from hydra import compose, initialize
from pydantic import BaseModel

from flower_classifier.flower_predictor import FlowerPredictor

app = FastAPI(title="Flower Classifier")

PAGE_STYLE = """
body {
  font-family: "Segoe UI", Arial, sans-serif;
  background: linear-gradient(135deg, #fdf2f8, #ecfdf5);
  min-height: 100vh;
  margin: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #1f2937;
}
.card {
  background: white;
  padding: 32px 40px;
  border-radius: 16px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
  width: 420px;
  text-align: center;
}
h1 { margin-top: 0; }
.subtitle { color: #6b7280; }
input[type=file] { margin: 20px 0; }
button, .back {
  background: #db2777;
  color: white;
  border: none;
  padding: 10px 24px;
  border-radius: 8px;
  font-size: 16px;
  cursor: pointer;
  text-decoration: none;
  display: inline-block;
}
button:hover, .back:hover { background: #be185d; }
.photo {
  max-width: 100%;
  max-height: 240px;
  border-radius: 12px;
  margin-bottom: 16px;
}
.bar-row { text-align: left; margin: 10px 0; }
.bar-label {
  display: flex;
  justify-content: space-between;
  font-size: 14px;
}
.bar { background: #f3f4f6; border-radius: 6px; height: 10px; }
.bar-fill { background: #10b981; border-radius: 6px; height: 10px; }
"""

UPLOAD_BODY = """
<h1>🌸 Flower Classifier</h1>
<p class="subtitle">Upload a photo of a daisy, dandelion, rose,
sunflower or tulip.</p>
<form action="/result" method="post" enctype="multipart/form-data">
  <input type="file" name="file" accept="image/*" required><br>
  <button type="submit">Predict</button>
</form>
"""


class Prediction(BaseModel):
    """Answer of the /predict endpoint, checked by Pydantic."""
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


@lru_cache
def get_predictor() -> FlowerPredictor:
    """Read the Hydra config and load the model only once."""
    with initialize(version_base="1.3", config_path="../../conf"):
        cfg = compose(config_name="config")
    return FlowerPredictor(cfg.output.model_path,
                           cfg.output.class_names_path,
                           cfg.data.height, cfg.data.width,
                           cfg.data.load_margin)


def run_prediction(image_bytes: bytes) -> dict:
    """Predict the flower; a file that is not an image gives error 400."""
    try:
        return get_predictor().predict(image_bytes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


def render_page(body: str) -> str:
    """Put the body in a full HTML page with the shared CSS style."""
    return f"""
<html>
  <head>
    <meta charset="utf-8">
    <title>Flower Classifier</title>
    <style>{PAGE_STYLE}</style>
  </head>
  <body>
    <div class="card">{body}</div>
  </body>
</html>
"""


def render_bars(probabilities: dict) -> str:
    """Make one bar per flower class, as wide as its probability."""
    sorted_items = sorted(probabilities.items(),
                          key=lambda item: item[1], reverse=True)
    rows = []
    for name, prob in sorted_items:
        rows.append(f"""
<div class="bar-row">
  <div class="bar-label">
    <span>{escape(name)}</span>
    <span>{prob:.1%}</span>
  </div>
  <div class="bar">
    <div class="bar-fill" style="width: {prob:.1%}"></div>
  </div>
</div>
""")
    return "".join(rows)


@app.get("/", response_class=HTMLResponse)
def upload_page():
    """Show the page with the upload form."""
    return render_page(UPLOAD_BODY)


@app.get("/health")
def health():
    """Health check: tells that the app is running."""
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile):
    """API endpoint: upload an image, get the prediction as JSON."""
    image_bytes = await file.read()
    return run_prediction(image_bytes)


@app.post("/result", response_class=HTMLResponse)
async def result_page(file: UploadFile):
    """Form endpoint: upload an image, get the prediction as a page."""
    image_bytes = await file.read()
    prediction = run_prediction(image_bytes)

    photo = base64.b64encode(image_bytes).decode()
    content_type = escape(file.content_type or "image/jpeg")
    body = f"""
<img class="photo" src="data:{content_type};base64,{photo}">
<h1>It is a {escape(prediction["predicted_class"])}!</h1>
<p class="subtitle">Confidence: {prediction["confidence"]:.1%}</p>
{render_bars(prediction["probabilities"])}
<p><a class="back" href="/">Try another photo</a></p>
"""
    return render_page(body)
