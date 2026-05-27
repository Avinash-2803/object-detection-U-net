

import json
import uuid
from pathlib import Path

from PIL import Image

from django.shortcuts import render
from django.conf import settings
from django.views.decorators.http import require_http_methods

from detector.pipeline import run as run_pipeline


# ---------------------------------------------------
# RESULTS DIRECTORY
# ---------------------------------------------------

RESULTS_DIR = Path(settings.MEDIA_ROOT) / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------
# CLASS → HEX COLOR MAP
# Extend this dict with your model's actual class names.
# ---------------------------------------------------

CLASS_COLORS = {

    "airplane": (255, 180, 180),
    "car": (255, 210, 210),
    "person": (220, 220, 255),

    "default": (255, 200, 200),
}


# ---------------------------------------------------
# HOME PAGE
# ---------------------------------------------------

@require_http_methods(["GET"])
def index(request):
    return render(request, "index.html")


# ---------------------------------------------------
# ANALYSE IMAGE
# ---------------------------------------------------

@require_http_methods(["POST"])
def analyse(request):


    if "image" not in request.FILES:
        return render(request, "index.html",
                      {"error": "Please select an image file."})

    upload = request.FILES["image"]

    if not upload.content_type.startswith("image/"):
        return render(request, "index.html",
                      {"error": "Uploaded file is not an image."})

    try:
        pil_img = Image.open(upload).convert("RGB")
    except Exception as e:
        return render(request, "index.html",
                      {"error": f"Could not open image: {e}"})

   
    try:
        result = run_pipeline(pil_img)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return render(request, "index.html",
                      {"error": f"Model inference failed: {e}"})

    fname     = f"{uuid.uuid4().hex}.png"
    save_path = RESULTS_DIR / fname

    try:
        Image.fromarray(result["annotated_np"]).save(str(save_path))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return render(request, "index.html",
                      {"error": f"Could not save annotated image: {e}"})

    # Build the URL Django will serve the file from
    annotated_url = settings.MEDIA_URL.rstrip("/") + "/results/" + fname

    for obj in result["objects"]:
        obj["color"] = CLASS_COLORS.get(obj["label"], CLASS_COLORS["default"])

    result_json = json.dumps(
        {
            "scene_labels":         result["scene_labels"],
            "objects":              result["objects"],
            "semantic_description": result["semantic_description"],
        },
        indent=2,
        default=str,   # safety net for any non-serialisable values
    )


    total_objects  = sum(obj["count"] for obj in result["objects"])
    unique_classes = len(result["objects"])

 
    context = {
        "annotated_url":        annotated_url,
        "scene_labels":         result["scene_labels"],
        "objects":              result["objects"],
        "semantic_description": result["semantic_description"],
        "result_json":          result_json,
        "total_objects":        total_objects,
        "unique_classes":       unique_classes,
        "original_name":        upload.name,
    }

    return render(request, "results.html", context)