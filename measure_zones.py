#!/usr/bin/env python3
"""
End-to-end measurement (Algorithm 1): Mask R-CNN segmentation, minimum enclosing
circle refinement, pixel-to-millimetre conversion and, optionally, disk
classification.

For every image:
  1. Mask R-CNN predicts disk and inhibition-zone instances (score >= --score-thresh).
  2. Each zone mask is refined: the largest external contour (OpenCV findContours,
     Suzuki-Abe border following) is enclosed by its minimum enclosing circle,
     which is drawn as a filled circular mask.
  3. Diameter in mm:  D = (2 / ppm) * sqrt(A / pi),  A = pixels inside the circle,
     ppm = 8.5 px/mm at 1024 px image width, scaled with the image width.
  4. Optional: the disk nearest the zone centre is cropped, resized to 60 x 60 and
     classified with a model from classification/train_classifier.py.

With --no-postprocess the raw mask area is used instead of the fitted circle.

Usage
    python measure_zones.py --model-dir ../segmentation/output_radial_seed9 --images path/to/test
    python measure_zones.py --model-dir ... --images ... \
        --classifier ../classification/output_baseline/best_model_baseline.keras
"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np
import pandas as pd
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

PPM_REF = 8.5
REF_WIDTH = 1024
CLS_SIZE = (60, 60)


def min_enclosing_circle_mask(mask):
    """Algorithm 3: filled minimum enclosing circle of the largest contour."""
    mask_u8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask_u8, None
    largest = max(contours, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(largest)
    circle = np.zeros_like(mask_u8)
    cv2.circle(circle, (int(round(cx)), int(round(cy))), int(round(r)), 1, thickness=-1)
    return circle, (cx, cy, r)


def diameter_mm(area_px, ppm):
    return 2.0 / ppm * math.sqrt(area_px / math.pi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True,
                    help="output folder of train_maskrcnn.py (config.yaml, model_final.pth, class_names.json)")
    ap.add_argument("--images", required=True, help="folder of plate images")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--no-postprocess", action="store_true", help="use the raw mask area")
    ap.add_argument("--classifier", help="Keras disk classifier (.keras)")
    ap.add_argument("--classifier-classes", help="class_names.json of the classifier "
                    "(default: next to the .keras file)")
    ap.add_argument("--out", default="zone_measurements.csv")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "segmentation"))
    import radial_variance_loss  # noqa: F401  (registers the custom mask head)

    cfg = get_cfg()
    cfg.merge_from_file(os.path.join(args.model_dir, "config.yaml"))
    cfg.MODEL.WEIGHTS = os.path.join(args.model_dir, "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score_thresh
    predictor = DefaultPredictor(cfg)

    with open(os.path.join(args.model_dir, "class_names.json")) as f:
        seg_names = json.load(f)
    # zone class as in the training notebooks: 'object' or 'inhibition_zone', else index 1
    zone_id = next((i for i, nm in enumerate(seg_names) if nm in ("object", "inhibition_zone")), 1)
    disk_id = next((i for i in range(len(seg_names)) if i != zone_id), None)

    classifier, cls_names = None, None
    if args.classifier:
        import tensorflow as tf
        classifier = tf.keras.models.load_model(args.classifier)
        names_file = args.classifier_classes or os.path.join(os.path.dirname(args.classifier), "class_names.json")
        with open(names_file) as f:
            cls_names = json.load(f)

    rows = []
    paths = sorted(p for ext in ("jpg", "jpeg", "png", "JPG", "PNG")
                   for p in glob.glob(os.path.join(args.images, f"*.{ext}")))
    for path in paths:
        img = cv2.imread(path)
        if img is None:
            continue
        ppm = PPM_REF * img.shape[1] / REF_WIDTH
        inst = predictor(img)["instances"].to("cpu")
        classes = inst.pred_classes.numpy()
        scores = inst.scores.numpy()
        masks = inst.pred_masks.numpy()
        boxes = inst.pred_boxes.tensor.numpy()
        disk_idx = np.where(classes == disk_id)[0] if disk_id is not None else np.array([], int)
        disk_centres = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes[disk_idx]])

        for k in np.where(classes == zone_id)[0]:
            if args.no_postprocess:
                region, fit = masks[k].astype(np.uint8), None
            else:
                region, fit = min_enclosing_circle_mask(masks[k])
            area = int(region.sum())
            if area == 0:
                continue
            ys, xs = np.nonzero(region)
            cx, cy = (fit[0], fit[1]) if fit else (xs.mean(), ys.mean())
            row = {"Image": os.path.basename(path), "Instance": int(k), "Score": float(scores[k]),
                   "Centre_x_px": float(cx), "Centre_y_px": float(cy),
                   "Area_px": area, "Diameter_mm": diameter_mm(area, ppm)}

            if classifier is not None and len(disk_idx):
                j = disk_idx[np.argmin(np.hypot(*(disk_centres - [cx, cy]).T))]
                x1, y1, x2, y2 = boxes[j].astype(int)
                crop = img[max(y1, 0):y2, max(x1, 0):x2]
                if crop.size:
                    crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), CLS_SIZE,
                                      interpolation=cv2.INTER_LINEAR).astype("float32")
                    probs = classifier.predict(crop[None], verbose=0)[0]
                    row["Disk_class"] = cls_names[int(np.argmax(probs))]
                    row["Disk_prob"] = float(np.max(probs))
            rows.append(row)

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"{len(rows)} zones from {len(paths)} images -> {args.out}")


if __name__ == "__main__":
    main()
