"""
main.py
FastAPI server for ITIN Emotion Classifier prediction.

Provides REST API endpoint for frontend to predict emotions
from image + text input using the trained ITIN model.

Usage:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Swagger UI:
    http://localhost:8000/docs
"""

from __future__ import annotations

import io
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision
from torchvision import transforms
from PIL import Image
from transformers import BertTokenizer, BertModel, AutoTokenizer, AutoModelForSequenceClassification

from fastapi import FastAPI, File, Form, Request, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from itin_model import ITINConfig, ITINEmotionClassifier
from predict import (
    extract_single_image_region_features,
    load_region_backbone,
    load_label_scale,
    load_va_stats,
    predict_va,
    map_va_to_8,
    predict_sample,
)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
CHECKPOINT_PATH = Path("./Dataset/Checkpoints/itin_best.pt")
VA_MODEL_DIR = Path("./Dataset/Checkpoints/va_regressor")
VA_STATS_PATH = Path("./Dataset/VA/va_summary.json")
K_REGIONS = 36
MAX_TEXT_LEN = 64
VA_MAX_LEN = 128
BACKBONE = "resnet50"

# ──────────────────────────────────────────────
# Global state (populated at startup)
# ──────────────────────────────────────────────
state: dict = {}


def _load_models():
    """Load all models into memory once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FastAPI] Using device: {device}")

    # ── Load ITIN checkpoint ──
    checkpoint_path = CHECKPOINT_PATH.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg_dict = checkpoint["cfg"]
    class_names = checkpoint["classes"]
    print(f"[FastAPI] Classes: {class_names}")

    # ── BERT tokenizer ──
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased")

    # ── ResNet18 for global image features ──
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")

    # ── Build ITIN model ──
    cfg = ITINConfig(**cfg_dict)
    model = ITINEmotionClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print("[FastAPI] ITIN model loaded!")

    # ── Region backbone for feature extraction ──
    expected_dim = int(cfg_dict.get("img_dim", 2048))
    backbone_name = BACKBONE
    if expected_dim == 512 and backbone_name == "resnet50":
        backbone_name = "resnet18"
    region_model, region_tf, _ = load_region_backbone(backbone_name, device)

    # ── Detection config (ink-bbox) ──
    det_cfg = {
        "invert": "auto",
        "binarize": "otsu",
        "dilate": 7,
        "close_iter": 2,
        "open_iter": 0,
        "min_area": 300,
        "merge_iou": 0.15,
    }

    # ── Image transform (for global branch) ──
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # ── VA regressor (optional) ──
    use_va = bool(getattr(cfg, "use_va", False))
    va_tokenizer = None
    va_model = None
    va_label_scale = None
    va_stats = None

    if use_va:
        va_model_dir = VA_MODEL_DIR.resolve()
        if va_model_dir.exists():
            print(f"[FastAPI] Loading VA regressor from: {va_model_dir}")
            va_tokenizer = AutoTokenizer.from_pretrained(va_model_dir)
            va_model = AutoModelForSequenceClassification.from_pretrained(
                va_model_dir
            ).to(device).eval()
            va_label_scale = load_label_scale(va_model_dir)
            va_stats = load_va_stats(VA_STATS_PATH)
            print("[FastAPI] VA regressor loaded!")
        else:
            print(f"[FastAPI][WARN] VA model dir not found: {va_model_dir}. VA disabled.")
            use_va = False

    state.update({
        "device": device,
        "model": model,
        "tokenizer": tokenizer,
        "class_names": class_names,
        "cfg": cfg,
        "region_model": region_model,
        "region_tf": region_tf,
        "det_cfg": det_cfg,
        "img_transform": img_transform,
        "use_va": use_va,
        "va_tokenizer": va_tokenizer,
        "va_model": va_model,
        "va_label_scale": va_label_scale,
        "va_stats": va_stats,
    })
    print("[FastAPI] All models loaded and ready!")


# ──────────────────────────────────────────────
# FastAPI Lifespan (startup / shutdown)
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    _load_models()
    yield
    # Cleanup
    state.clear()
    torch.cuda.empty_cache()


# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────
app = FastAPI(
    title="ITIN Emotion Classifier API",
    description=(
        "API prediksi emosi dari gambar + teks menggunakan model ITIN "
        "(Image-Text Interaction Network) multimodal."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — izinkan semua origin agar frontend bisa akses
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Jinja2 Templates ──
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the web UI."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": bool(state.get("model")),
        "device": str(state.get("device", "unknown")),
        "classes": state.get("class_names", []),
        "use_va": state.get("use_va", False),
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(..., description="Image file (PNG/JPG/BMP)"),
    text: str = Form(..., description="Text input associated with the image (required)"),
):
    """
    Predict emotion from image + text.

    - **image**: Upload gambar (wajib)
    - **text**: Teks terkait gambar (wajib — model multimodal membutuhkan teks)

    Returns:
        JSON with prediction, confidence, probabilities, and VA info.
    """
    if not state.get("model"):
        raise HTTPException(status_code=503, detail="Model belum di-load. Coba lagi nanti.")

    if not text or not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Teks wajib diisi. Model multimodal membutuhkan input teks untuk menganalisis emosi dengan akurat."
        )

    start_time = time.time()

    device = state["device"]
    model = state["model"]
    tokenizer = state["tokenizer"]
    class_names = state["class_names"]

    try:
        # ── 1. Read uploaded image ──
        img_bytes = await image.read()
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Save to temp file (needed by region feature extractor)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            pil_img.save(tmp, format="PNG")
            tmp_path = Path(tmp.name)

        # ── 2. Extract region features (ink-bbox) ──
        region_feats_np, _, _, _, _ = extract_single_image_region_features(
            img_path=tmp_path,
            model=state["region_model"],
            tf_img=state["region_tf"],
            device=device,
            k=K_REGIONS,
            det_cfg=state["det_cfg"],
        )
        region_feats = torch.from_numpy(region_feats_np.astype(np.float32))

        # Cleanup temp file
        tmp_path.unlink(missing_ok=True)

        # ── 3. Global image tensor ──
        img_tensor = state["img_transform"](pil_img)

        # ── 4. Tokenize text ──
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_LEN,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attn_mask = enc["attention_mask"].squeeze(0)

        # ── 5. VA features (if enabled) ──
        va_tensor = None
        va_values = None
        va_label = None

        if state["use_va"] and state["va_model"] is not None:
            va_values = predict_va(
                text,
                state["va_tokenizer"],
                state["va_model"],
                device,
                max_len=VA_MAX_LEN,
                label_scale=state["va_label_scale"],
            )
            va_tensor = torch.tensor(va_values, dtype=torch.float32)
            va_label, va_z = map_va_to_8(
                float(va_values[0]), float(va_values[1]), state["va_stats"]
            )

        # ── 6. Predict ──
        pred_class, confidence, all_probs = predict_sample(
            model, region_feats, input_ids, attn_mask,
            img_tensor, device, class_names, va=va_tensor,
        )

        elapsed = time.time() - start_time

        # ── Build response ──
        response = {
            "prediction": pred_class,
            "confidence": round(confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in all_probs.items()},
            "inference_time_s": round(elapsed, 3),
        }

        if va_values is not None:
            response["va"] = {
                "valence": round(float(va_values[0]), 4),
                "arousal": round(float(va_values[1]), 4),
            }
            if va_label is not None:
                response["va_emotion_8"] = va_label

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ──────────────────────────────────────────────
# Run directly (optional)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
