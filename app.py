from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "resnet50_plant_nutrient_model_25mb.pth"

# This order must match the ImageFolder mapping used during training:
# Potassium=0, Nitrogen=1, Healthy=2.
CLASS_NAMES = ["Potassium Deficiency", "Nitrogen Deficiency", "Healthy"]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load compressed ResNet-50 model
model = models.resnet50(weights=None)
model.fc = nn.Linear(2048, len(CLASS_NAMES))

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

state_dict = checkpoint["state_dict"]
scales = checkpoint["scales"]

for key, value in state_dict.items():
    if key in scales:
        state_dict[key] = value.float() * scales[key]

model.load_state_dict(state_dict)
model.to(device)
model.eval()

# Inference preprocessing matches training validation/test preprocessing.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    probabilities = None
    error = None

    if request.method == "POST":
        uploaded = request.files.get("leaf_image")
        if uploaded is None or uploaded.filename == "":
            error = "Please choose a leaf image first."
        elif not allowed_file(uploaded.filename):
            error = "Please upload a PNG, JPG, JPEG, or WEBP image."
        else:
            try:
                image = Image.open(uploaded.stream).convert("RGB")
                input_tensor = transform(image).unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits = model(input_tensor)
                    probs = torch.softmax(logits, dim=1)[0]
                best_idx = int(torch.argmax(probs).item())
                prediction = CLASS_NAMES[best_idx]
                confidence = float(probs[best_idx].item()) * 100
                probabilities = [
                    {"name": name, "percent": float(probs[i].item()) * 100}
                    for i, name in enumerate(CLASS_NAMES)
                ]
            except (UnidentifiedImageError, OSError, ValueError):
                error = "The uploaded file could not be read as an image. Please try another image."

    return render_template(
        "index.html", prediction=prediction, confidence=confidence,
        probabilities=probabilities, error=error
    )

if __name__ == "__main__":
    # Local development only. For hosting, use: gunicorn app:app
    app.run(host="127.0.0.1", port=5000, debug=False)
