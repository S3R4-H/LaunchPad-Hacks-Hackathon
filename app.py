"""
Step 2: Florina — Flask Web Application Server (app.py)

Serves the Florina web interface ("The Digital Florist & 1884 Botanical Companion"),
exposes the MobileNetV2 classification endpoint (/api/classify), and provides the
102-species verified botanical & floriography database (/api/flowers).
"""

import io
import json
import time
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image

from model_engine import FlorinaClassifierEngine

ROOT_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "templates"),
    static_folder=str(ROOT_DIR / "static"),
)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

MODEL_PATH = ROOT_DIR / "models" / "mobilenetv3_flowers102_320.keras"
DB_PATH = ROOT_DIR / "data" / "flowers_102_verified.json"

# Load classifier engine & verified 102 database once at startup (and auto-reload if .keras file updates)
engine = FlorinaClassifierEngine(model_path=MODEL_PATH, db_path=DB_PATH)
_model_mtime = MODEL_PATH.stat().st_mtime


def get_engine() -> FlorinaClassifierEngine:
    global engine, _model_mtime
    current_mtime = MODEL_PATH.stat().st_mtime
    if current_mtime != _model_mtime:
        engine = FlorinaClassifierEngine(model_path=MODEL_PATH, db_path=DB_PATH)
        _model_mtime = current_mtime
    return engine


with open(ROOT_DIR / "models" / "training_history_v3_320.json", "r", encoding="utf-8") as f:
    training_history = json.load(f)

SAMPLE_IMAGES_META = [
    {"filename": "41_barberton_daisy.jpg", "label": "Barberton Daisy (#41)"},
    {"filename": "77_passion_flower.jpg", "label": "Passion Flower (#77)"},
    {"filename": "43_sword_lily.jpg", "label": "Sword Lily (#43)"},
    {"filename": "64_silverbush.jpg", "label": "Silverbush (#64)"},
    {"filename": "95_bougainvillea.jpg", "label": "Bougainvillea (#95)"},
    {"filename": "46_wallflower.jpg", "label": "Wallflower (#46)"},
    {"filename": "20_giant_white_arum_lily.jpg", "label": "Giant White Arum Lily (#20)"},
    {"filename": "52_wild_pansy.jpg", "label": "Wild Pansy (#52)"},
]


@app.route("/")
def index():
    return render_template(
        "index.html",
        sample_images=SAMPLE_IMAGES_META,
        backend_name=engine.backend_name,
        training_history=training_history,
        total_flowers=len(engine.flowers_db),
    )


@app.route("/api/flowers", methods=["GET"])
def get_flowers():
    return jsonify(
        {
            "total": len(engine.flowers_db),
            "flowers": engine.flowers_db,
            "training_history": training_history,
        }
    )


@app.route("/api/classify", methods=["POST"])
def classify_flower():
    t0 = time.time()
    img = None
    source_label = ""

    # Case 1: User clicked one of the 8 sample flower photos
    if request.is_json and "sample_filename" in request.json:
        sample_name = Path(request.json["sample_filename"]).name
        sample_path = ROOT_DIR / "data" / "sample_images" / sample_name
        if not sample_path.exists():
            return jsonify({"error": f"Sample image not found: {sample_name}"}), 404
        img = Image.open(sample_path)
        source_label = sample_name

    # Case 2: User uploaded their own flower photo
    elif "file" in request.files:
        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "No image file selected."}), 400
        raw_bytes = uploaded.read()
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            source_label = uploaded.filename
        except Exception as exc:
            return jsonify({"error": f"Invalid image file: {exc}"}), 400
    else:
        return jsonify({"error": "Please upload an image or pick a sample flower."}), 400

    active_engine = get_engine()
    predictions = active_engine.predict(img, top_k=3)
    elapsed_ms = round((time.time() - t0) * 1000, 1)

    return jsonify(
        {
            "source": source_label,
            "inference_ms": elapsed_ms,
            "backend": active_engine.backend_name,
            "predictions": predictions,
        }
    )


@app.route("/assets/<path:filename>")
def serve_assets(filename: str):
    return send_from_directory(ROOT_DIR / "assets", filename)


@app.route("/sample_images/<path:filename>")
def serve_sample_images(filename: str):
    return send_from_directory(ROOT_DIR / "data" / "sample_images", filename)


@app.route("/model_assets/<path:filename>")
def serve_model_assets(filename: str):
    return send_from_directory(ROOT_DIR / "models", filename)


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 5000))
    print("\n" + "=" * 64)
    print("  FLORINA - The Digital Florist & Botanical Companion")
    print(f"  Model Engine : {engine.backend_name}")
    print(f"  Database     : {len(engine.flowers_db)} Verified Oxford Flower Species")
    print(f"  Local URL    : http://127.0.0.1:{port}")
    print("=" * 64 + "\n")
    app.run(host="0.0.0.0", port=port, debug=False)
