
import os
import cv2
import numpy as np

from ultralytics import YOLO


print("SEGMENTATION.PY LOADED")


# ---------------------------------------------------
# BASE DIRECTORY
# ---------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# ---------------------------------------------------
# MODEL PATH
# ---------------------------------------------------

MODEL_PATH = os.path.join(
    os.path.dirname(BASE_DIR),
    "model_assets",
    "U-Net.pt"
)

print("MODEL PATH:", MODEL_PATH)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = YOLO(MODEL_PATH)

print("MODEL TASK:", model.task)


# ---------------------------------------------------
# SEGMENT IMAGE
# ---------------------------------------------------

def segment_image(image_path):

    image = cv2.imread(image_path)

    results = model.predict(
        source=image,
        conf=0.25,
        save=False
    )

    result = results[0]

    print("MASKS:", result.masks)

    overlay = image.copy()

    objects_data = []

    # ---------------------------------------------------
    # CHECK MASKS
    # ---------------------------------------------------

    if result.masks is not None:

        masks = result.masks.data.cpu().numpy()

        boxes = result.boxes

        for i in range(len(masks)):

            mask = masks[i]

            # Resize mask
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0])
            )

            # Binary mask
            binary_mask = (
                mask > 0.5
            ).astype(np.uint8)

            # Pixel area
            pixel_area = int(
                np.sum(binary_mask)
            )

            # Class info
            class_id = int(
                boxes.cls[i]
            )

            confidence = float(
                boxes.conf[i]
            )

            class_name = model.names[class_id]

            # Bounding box
            box = boxes.xyxy[i].cpu().numpy()

            x1, y1, x2, y2 = map(
                int,
                box
            )

            # Random color
            color = list(
                np.random.randint(
                    0,
                    255,
                    size=3
                )
            )

            # ---------------------------------------------------
            # DRAW MASK
            # ---------------------------------------------------

            colored_mask = np.zeros_like(image)

            colored_mask[
                binary_mask == 1
            ] = color

            overlay = cv2.addWeighted(
                overlay,
                1,
                colored_mask,
                0.5,
                0
            )

            # ---------------------------------------------------
            # DRAW BOX
            # ---------------------------------------------------

            cv2.rectangle(
                overlay,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # ---------------------------------------------------
            # LABEL
            # ---------------------------------------------------

            label = (
                f"{class_name} "
                f"{confidence:.2f}"
            )

            cv2.putText(
                overlay,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            objects_data.append({

                "class_name": class_name,

                "confidence": round(
                    confidence,
                    2
                ),

                "pixel_area": pixel_area,

                "box": [
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                ]
            })

    return overlay, objects_data

