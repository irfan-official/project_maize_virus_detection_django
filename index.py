# index.py — Django + TF inference (fixed context keys for index.html)

import os, sys, uuid, traceback
from pathlib import Path
from datetime import datetime

from django.conf import settings
from django.core.management import execute_from_command_line
from django.http import HttpResponse, HttpResponseBadRequest
from django.urls import path
from django.views.decorators.csrf import csrf_exempt
from django.template import engines
from django.utils.html import escape
from django.conf.urls.static import static

BASE_DIR    = Path(__file__).resolve().parent
MODELS_DIR  = BASE_DIR / "models"
IMAGES_DIR  = BASE_DIR / "images"
RESULTS_DIR = BASE_DIR / "result"
VIEWS_DIR   = BASE_DIR / "views"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
VIEWS_DIR.mkdir(parents=True, exist_ok=True)

SECRET = "dev-secret"
DEBUG = True

if not settings.configured:
    settings.configure(
        DEBUG=DEBUG,
        SECRET_KEY=SECRET,
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=["*"],
        INSTALLED_APPS=[
            "django.contrib.contenttypes",
            "django.contrib.auth",
            "django.contrib.sessions",
            "django.contrib.messages",
            "django.contrib.staticfiles",
        ],
        MIDDLEWARE=[
            "django.middleware.security.SecurityMiddleware",
            "django.contrib.sessions.middleware.SessionMiddleware",
            "django.middleware.common.CommonMiddleware",
            "django.middleware.csrf.CsrfViewMiddleware",
            "django.contrib.auth.middleware.AuthenticationMiddleware",
            "django.contrib.messages.middleware.MessageMiddleware",
        ],
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "DIRS": [str(VIEWS_DIR)],
            "APP_DIRS": True,
            "OPTIONS": {"context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]},
        }],
        STATIC_URL="/static/",
        STATIC_ROOT=str(BASE_DIR / "staticfiles"),
        MEDIA_URL="/media/",
        MEDIA_ROOT=str(IMAGES_DIR),
    )

# serve result files too
RESULTS_URL  = "/result/"
RESULTS_ROOT = str(RESULTS_DIR)

# -------- TF / Keras --------
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as preprocess_v2
from PIL import Image

FORCED_MODEL = (MODELS_DIR / "v2b2_model.keras").resolve()
CLASS_NAMES = [
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
]
IMG_SIZE = 380

_model = None
_model_name = None

def _load_model_once():
    global _model, _model_name
    if _model is not None:
        return _model
    if not FORCED_MODEL.exists():
        raise FileNotFoundError(f"Model file not found: {FORCED_MODEL}")
    print(f"[INIT] Loading model from {FORCED_MODEL}")
    _model = keras.models.load_model(FORCED_MODEL.as_posix(), compile=False)
    _model_name = FORCED_MODEL.name
    return _model

def _prep_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img, dtype=np.float32)
    x = preprocess_v2(x)
    return np.expand_dims(x, axis=0)

def _predict(image_path: Path):
    model = _load_model_once()
    x = _prep_image(image_path)
    probs = model.predict(x, verbose=0)[0]  # (num_classes,)
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    return idx, conf, probs.tolist()

# -------- Helpers --------
def _save_uploaded(fileobj, dest_dir: Path) -> Path:
    ext = Path(fileobj.name).suffix.lower() or ".jpg"
    fname = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
    dest = dest_dir / fname
    with open(dest, "wb") as f:
        for chunk in fileobj.chunks() if hasattr(fileobj, "chunks") else [fileobj.read()]:
            f.write(chunk)
    print(f"[UPLOAD] Saved -> {dest}")
    return dest

def _write_result_excel(stem: str, probs: list, pred_idx: int, conf: float) -> Path:
    import pandas as pd
    rows = [{"Class": n, "Probability": float(p)} for n, p in zip(CLASS_NAMES, probs)]
    rows.append({"Class": "PREDICTION", "Probability": float(conf)})
    out = RESULTS_DIR / f"{stem}.xlsx"
    try:
        pd.DataFrame(rows).to_excel(out, index=False, sheet_name="Result")
        print(f"[RESULT] Excel -> {out}")
        return out
    except Exception as e:
        out_csv = RESULTS_DIR / f"{stem}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[RESULT] Excel failed ({e}); CSV -> {out_csv}")
        return out_csv

# -------- View --------
@csrf_exempt
def index(request):
    template = engines["django"].get_template("index.html")
    # initialize EXACT keys the template expects
    ctx = {
        "model_name": _model_name or FORCED_MODEL.name,
        "uploaded_name": None,
        "pred_label": None,
        "pred_conf": None,
        "probs": None,          # list of (class, prob)
        "image_url": None,
        "excel_url": None,
        "error": None,
    }

    # ensure model is ready so model_name shows
    try:
        _load_model_once()
        ctx["model_name"] = _model_name or FORCED_MODEL.name
    except Exception as e:
        ctx["error"] = f"Model load error: {escape(str(e))}"
        return HttpResponse(template.render(ctx, request))

    if request.method == "POST":
        if "image" not in request.FILES:
            return HttpResponseBadRequest("No image uploaded (field must be named 'image').")
        try:
            uploaded = request.FILES["image"]
            dest = _save_uploaded(uploaded, IMAGES_DIR)
            rel_url = settings.MEDIA_URL + dest.name

            pred_idx, conf, probs = _predict(dest)
            pred_label = CLASS_NAMES[pred_idx]
            conf_pct = f"{round(conf * 100.0, 2)}%"

            out_path = _write_result_excel(dest.stem, probs, pred_idx, conf)
            excel_url = f"{RESULTS_URL}{Path(out_path).name}"

            # ---- keys MATCH the template ----
            ctx.update({
                "uploaded_name": dest.name,
                "pred_label": pred_label,
                "pred_conf": conf_pct,
                "probs": list(zip(CLASS_NAMES, probs)),  # iterable of (cname, prob)
                "image_url": rel_url,
                "excel_url": excel_url,
            })
        except Exception as e:
            traceback.print_exc()
            ctx["error"] = f"Prediction failed: {escape(str(e))}"

    return HttpResponse(template.render(ctx, request))

# -------- URLs / static --------
urlpatterns = [
    path("", index, name="index"),
]
urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
urlpatterns += static(RESULTS_URL, document_root=RESULTS_ROOT)

if __name__ == "__main__":
    # python index.py runserver 0.0.0.0:8000
    execute_from_command_line(sys.argv)
