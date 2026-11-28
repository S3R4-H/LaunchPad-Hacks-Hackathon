"""
Download 1 real-world internet photo per species (for all 102 Oxford classes)
from Wikipedia/GBIF into data/internet_test/ and evaluate MobileNetV3Large (or V2)
on completely unseen wild web images.

Usage:
  python3 scripts/test_internet_102.py          # Download missing + evaluate MobileNetV3
  python3 scripts/test_internet_102.py --v2     # Evaluate MobileNetV2 on the same folder
  python3 scripts/test_internet_102.py --eval-only  # Skip download, test existing folder
"""

import argparse
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model_engine import FlorinaClassifierEngine  # noqa: E402

OUT_DIR = ROOT_DIR / "data" / "internet_test"
DB_PATH = ROOT_DIR / "data" / "flowers_102_verified.json"
HEADERS = {"User-Agent": "FlorinaBotanicalTest/1.0 (https://github.com/florina-app)"}


def fetch_json(url: str, timeout: int = 12) -> dict | None:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def download_image(url: str, dest: Path, timeout: int = 15) -> bool:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.save(dest, format="JPEG", quality=92)
        return True
    except Exception:
        return False


def find_wikipedia_image(query_name: str) -> str | None:
    slug = urllib.parse.quote(query_name.replace(" ", "_"))
    data = fetch_json(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}")
    if data:
        for key in ("originalimage", "thumbnail"):
            src = (data.get(key) or {}).get("source", "")
            if src and not src.lower().endswith(".svg"):
                return src
    return None


def find_gbif_image(usage_key: int | None) -> str | None:
    if not usage_key:
        return None
    data = fetch_json(
        f"https://api.gbif.org/v1/occurrence/search?taxonKey={usage_key}&mediaType=StillImage&limit=5"
    )
    if not data:
        return None
    for occ in data.get("results", []):
        for media in occ.get("media", []):
            if media.get("type") == "StillImage" and media.get("identifier"):
                return media["identifier"]
    return None


def download_all_102(db: list[dict]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    failed = []

    for item in db:
        kid = int(item["kaggle_id"])
        safe_name = item["display_name"].lower().replace(" ", "_").replace("'", "")
        dest = OUT_DIR / f"{kid:03d}_{safe_name}.jpg"
        if dest.exists():
            skipped += 1
            continue

        img_url = (
            find_wikipedia_image(item["scientific_name"])
            or find_wikipedia_image(item["display_name"])
            or find_gbif_image(item.get("gbif_usage_key"))
        )
        if img_url and download_image(img_url, dest):
            downloaded += 1
            print(f"[{kid:03d}/102] Downloaded {item['display_name']} -> {dest.name}")
        else:
            failed.append(item["display_name"])
            print(f"[{kid:03d}/102] FAILED {item['display_name']}")
        time.sleep(0.15)

    print(f"\nDownload complete: {downloaded} new, {skipped} already present, {len(failed)} failed.")
    if failed:
        print("Failed species:", ", ".join(failed))


def evaluate_folder(db: list[dict], model_path: Path):
    by_kaggle = {int(item["kaggle_id"]): item for item in db}
    engine = FlorinaClassifierEngine(model_path=model_path, db_path=DB_PATH)
    print(f"\nEvaluating {model_path.name} ({engine.backend_name}) on {OUT_DIR}...\n")

    files = sorted(OUT_DIR.glob("*.jpg"))
    if not files:
        print("No .jpg files found in", OUT_DIR)
        return

    top1_hits = 0
    top3_hits = 0
    total = 0

    for p in files:
        prefix = p.name.split("_", 1)[0]
        if not prefix.isdigit():
            continue
        expected_kid = int(prefix)
        expected_item = by_kaggle.get(expected_kid)
        if not expected_item:
            continue

        total += 1
        preds = engine.predict(Image.open(p), top_k=3)
        pred_kids = [int(x["kaggle_id"]) for x in preds]
        hit1 = pred_kids[0] == expected_kid
        hit3 = expected_kid in pred_kids
        if hit1:
            top1_hits += 1
        if hit3:
            top3_hits += 1

        mark = "✓" if hit1 else ("~" if hit3 else "✗")
        top1 = preds[0]
        print(
            f"{mark} #{expected_kid:03d} {expected_item['display_name']:28s} -> "
            f"#{top1['kaggle_id']:>3s} {top1['display_name']:28s} ({top1['confidence']:5.1f}%)"
        )

    if total:
        print(f"\n=== RESULTS ({model_path.name}) ===")
        print(f"Tested : {total} unseen internet photos")
        print(f"Top-1  : {top1_hits}/{total} ({top1_hits / total * 100:.2f}%)")
        print(f"Top-3  : {top3_hits}/{total} ({top3_hits / total * 100:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true", help="Test MobileNetV2 (224x224)")
    parser.add_argument("--v3-224", action="store_true", help="Test MobileNetV3Large (224x224)")
    parser.add_argument("--eval-only", action="store_true", help="Skip downloading, evaluate existing images")
    args = parser.parse_args()

    with open(DB_PATH, "r", encoding="utf-8") as f:
        flowers_db = json.load(f)

    if not args.eval_only:
        download_all_102(flowers_db)

    if args.v2:
        model_name = "mobilenetv2_flowers102.keras"
    elif args.v3_224:
        model_name = "mobilenetv3_flowers102-2.keras"
    else:
        model_name = "mobilenetv3_flowers102_320.keras"

    evaluate_folder(flowers_db, ROOT_DIR / "models" / model_name)
