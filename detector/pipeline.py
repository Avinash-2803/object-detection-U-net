

import cv2
from PIL import Image

from detector import scene_predictor
from detector.object_detector import detect


# ===================================================
# SEMANTIC DESCRIPTION
# ===================================================

def generate_semantic_description(objects):

    if not objects:

        return (
            "No significant objects "
            "were detected in the image."
        )

    # ---------------------------------------------------
    # MAJOR OBJECT
    # ---------------------------------------------------

    major_object = max(
        objects,
        key=lambda x: x["segmented_pixel_area"]
    )

    major_label = major_object["label"]

    major_area = major_object[
        "segmented_pixel_area"
    ]

    description = (

        f"Major class in the image is "
        f"'{major_label}' with segmented "
        f"pixel area of {major_area:,} px. "

    )

    # ---------------------------------------------------
    # SECONDARY CLASSES
    # ---------------------------------------------------

    secondary = []

    for obj in objects:

        if obj["label"] != major_label:

            secondary.append(

                f"{obj['label']} "
                f"({obj['segmented_pixel_area']:,} px)"
            )

    if secondary:

        description += (

            "Secondary classes include: "
            + ", ".join(secondary)
            + "."
        )

    return description


# ===================================================
# MAIN PIPELINE
# ===================================================

def run(pil_image: Image.Image) -> dict:

    # ---------------------------------------------------
    # RGB IMAGE
    # ---------------------------------------------------

    img = pil_image.convert("RGB")

    # ---------------------------------------------------
    # SCENE CLASSIFICATION
    # ---------------------------------------------------

    scene_labels = scene_predictor.predict(img)

    scene_labels = [str(s) for s in scene_labels]

    # ---------------------------------------------------
    # YOLOv8 SEGMENTATION
    # ---------------------------------------------------

    annotated_np, raw_detections = detect(img)

    # ---------------------------------------------------
    # RGB OUTPUT
    # ---------------------------------------------------

    annotated_np_rgb = cv2.cvtColor(
        annotated_np,
        cv2.COLOR_BGR2RGB
    )

    # ---------------------------------------------------
    # GROUP OBJECTS
    # ---------------------------------------------------

    groups = {}

    for det in raw_detections:

        cls = str(det["label"])

        conf = float(det["confidence"])

        seg_px = int(det["segmented_pixel_area"])

        bbox_px = int(det["bbox_area"])

        if cls not in groups:

            groups[cls] = {

                "label": cls,

                "count": 0,

                "bbox_area": 0,

                "segmented_pixel_area": 0,

                "instances": []
            }

        # -----------------------------------------------
        # UPDATE COUNTS
        # -----------------------------------------------

        groups[cls]["count"] += 1

        groups[cls]["bbox_area"] += bbox_px

        groups[cls][
            "segmented_pixel_area"
        ] += seg_px

        # -----------------------------------------------
        # STORE INSTANCE
        # -----------------------------------------------

        groups[cls]["instances"].append({

            "confidence": round(conf, 2),

            "pixel_area": seg_px,

            "bbox_area": bbox_px
        })

    # ---------------------------------------------------
    # SORT OBJECTS
    # ---------------------------------------------------

    objects = sorted(

        groups.values(),

        key=lambda x: x[
            "segmented_pixel_area"
        ],

        reverse=True
    )

    # ---------------------------------------------------
    # SEMANTIC DESCRIPTION
    # ---------------------------------------------------

    semantic_description = (
        generate_semantic_description(
            objects
        )
    )

    # ---------------------------------------------------
    # FINAL OUTPUT
    # ---------------------------------------------------

    return {

        "scene_labels": scene_labels,

        "objects": objects,

        "annotated_np": annotated_np_rgb,

        "raw_detections": raw_detections,

        "semantic_description": semantic_description,
    }