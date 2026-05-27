
import os
import cv2
import torch
import numpy as np

from ultralytics import YOLO
from PIL import Image


print("SEGMENTATION PIPELINE LOADED")


# ===================================================
# PYTORCH 2.6 FIX
# ===================================================

_original_load = torch.load


def patched_load(*args, **kwargs):

    kwargs["weights_only"] = False

    return _original_load(*args, **kwargs)


torch.load = patched_load


# ===================================================
# MODEL PATH
# ===================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    os.path.dirname(BASE_DIR),
    "model_assets",
    "U-Net.pt"
)

print("MODEL PATH:", MODEL_PATH)


# ===================================================
# LOAD YOLOv8 SEGMENTATION MODEL
# ===================================================

model = YOLO(MODEL_PATH)

print("MODEL TASK:", model.task)


# Restore torch.load
torch.load = _original_load


# ===================================================
# CLASS COLORS
# ===================================================

CLASS_COLORS = {

    "airplane": (0, 0, 255),
    "car": (0, 0, 255),
    "person": (0, 0, 255),

    "default": (0, 0, 255),
}


# ===================================================
# DETECTOR
# ===================================================

def detect(pil_image: Image.Image):

    try:

        # ===============================================
        # PIL → OpenCV
        # ===============================================

        image = np.array(
            pil_image.convert("RGB")
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

        h, w = image.shape[:2]

        # ===============================================
        # YOLOv8 SEGMENTATION INFERENCE
        # ===============================================

        results = model.predict(
            source=image,
            conf=0.25,
            save=False,
            verbose=False
        )

        result = results[0]

        print("MASKS:", result.masks)

        overlay = image.copy()

        objects_data = []

        # ===============================================
        # NO MASKS FOUND
        # ===============================================

        if result.masks is None:

            print("NO SEGMENTATION MASKS FOUND")

            overlay = cv2.cvtColor(
                overlay,
                cv2.COLOR_BGR2RGB
            )

            return overlay, []

        # ===============================================
        # EXTRACT MASKS + BOXES
        # ===============================================

        masks = result.masks.data.cpu().numpy()

        boxes = result.boxes

        # ===============================================
        # PROCESS EACH OBJECT
        # ===============================================

        for i in range(len(masks)):

            try:

                # ---------------------------------------
                # MASK
                # ---------------------------------------

                mask = masks[i]

                mask = cv2.resize(
                    mask,
                    (w, h)
                )

                binary_mask = (
                    mask > 0.5
                ).astype(np.uint8)

                # ---------------------------------------
                # SEGMENTED PIXEL AREA
                # ---------------------------------------

                pixel_area = int(
                    np.sum(binary_mask)
                )

                # ---------------------------------------
                # CLASS INFO
                # ---------------------------------------

                class_id = int(
                    boxes.cls[i].item()
                )

                confidence = float(
                    boxes.conf[i].item()
                )

                class_name = model.names[class_id]

                # ---------------------------------------
                # BOUNDING BOX
                # ---------------------------------------

                box = boxes.xyxy[i].cpu().numpy()

                x1, y1, x2, y2 = map(
                    int,
                    box
                )

                # Bounding box area
                bbox_area = int(
                    (x2 - x1) * (y2 - y1)
                )

                # ---------------------------------------
                # COLOR
                # ---------------------------------------

                color = CLASS_COLORS.get(
                    class_name,
                    CLASS_COLORS["default"]
                )

                # ---------------------------------------
                # MASK LAYER
                # ---------------------------------------

                mask_layer = np.zeros_like(
                    image,
                    dtype=np.uint8
                )

                mask_layer[
    binary_mask == 1
] = tuple(
    int(c * 0.8)
    for c in color
)

                # ---------------------------------------
                # TRANSPARENT OVERLAY
                # ---------------------------------------

                overlay = cv2.addWeighted(
                    overlay,
                    1.0,
                    mask_layer,
                    0.40,
                    0
                )

                # ---------------------------------------
                # CONTOURS
                # ---------------------------------------

                contours, _ = cv2.findContours(
                    binary_mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                cv2.drawContours(
                    overlay,
                    contours,
                    -1,
                    color,
                    1
                )

                # ---------------------------------------
                # BOUNDING BOX
                # ---------------------------------------

                cv2.rectangle(
                    overlay,
                    (x1, y1),
                    (x2, y2),
                    (255,255,255),
                    1
                )

                # ---------------------------------------
                # LABEL
                # ---------------------------------------

                label = (
                    f"{class_name} "
                    f"{confidence:.2f}"
                )

                cv2.putText(
                    overlay,
                    label,
                    (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255,255,255),
                    1
                )

                # ---------------------------------------
                # STORE OBJECT DATA
                # ---------------------------------------

                objects_data.append({

    "label": class_name,

    "confidence": round(
        confidence,
        2
    ),

    
    "segmented_pixel_area": int(pixel_area),

    "bbox_area": int(
        (x2 - x1) * (y2 - y1)
    ),

    "box": [
        float(x1),
        float(y1),
        float(x2),
        float(y2),
    ]
})

            except Exception as e:

                print(
                    f"ERROR PROCESSING MASK {i}: {e}"
                )

        # ===============================================
        # FINAL RGB OUTPUT
        # ===============================================

        overlay = cv2.cvtColor(
            overlay,
            cv2.COLOR_BGR2RGB
        )

        print(
            f"TOTAL SEGMENTED OBJECTS: "
            f"{len(objects_data)}"
        )

        return overlay, objects_data

    except Exception as e:

        print("DETECTOR ERROR:", e)

        blank = np.zeros(
            (512, 512, 3),
            dtype=np.uint8
        )

        return blank, []

