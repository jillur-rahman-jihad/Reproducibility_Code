#!/usr/bin/env python3
"""
End-to-end pipeline (Algorithm 1): load the trained Mask R-CNN and disk classifier,
and for every plate image output the antibiotic of each disk and its inhibition-zone
diameter in mm.

For every image:
  1. The image is resized to 512 x 512 and passed to Mask R-CNN
     (detections with score >= --score-thresh are kept). The predicted masks are
     resized back to the original image size (nearest neighbour).
  2. Each inhibition-zone mask is refined with the minimum enclosing circle
     (Algorithms 2-3): the largest external contour (OpenCV findContours, Suzuki-Abe
     border following) is enclosed by its minimum enclosing circle, which is drawn as
     a filled mask. With --no-postprocess the raw masks are used.
  3. For each detected disk, the region inside its bounding box is cropped from the
     original image, resized to a 60 x 60 patch and classified by the CNN.
  4. The zone belonging to the disk is the zone whose outline contains the disk
     centre. Its diameter is  D = (2 / ppm) * sqrt(A / pi),  where A is the number of
     pixels in the zone mask and ppm = 8.5 px/mm (1024 x 1024 images).
     A disk with no zone around it is reported as 6.0 mm (the disk diameter).

Usage
    python measure_zones.py --model-dir ../segmentation/output_radial_seed9 \
        --classifier ../classification/output_baseline/best_model_baseline.keras \
        --images path/to/test_images --out results.csv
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

MASKRCNN_SIZE = 512
PATCH_SIZE = 60
PPM = 8.5                 # px/mm at the native 1024 x 1024 resolution
NO_ZONE_DIAMETER = 6.0    # mm, the disk itself
ANTIBIOTIC_CLASS_NAMES = ['AK', 'AM10', 'AMC', 'CAZ', 'CIP', 'CN', 'CPD', 'CRO', 'ETP', 'F100',
                          'FEP', 'FF', 'FOX', 'MEM', 'NULL', 'PEF', 'SXT', 'TOB', 'TPZ']


def min_enclosing_circle_mask(mask):
    """Filled minimum enclosing circle of the largest external contour of a mask."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 3:
        return mask
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    circle = np.zeros(mask.shape, dtype=np.uint8)
    cv2.circle(circle, (int(cx), int(cy)), int(radius), 1, -1)
    return circle.astype(bool)


def zone_contains(zone_mask, point):
    """True if the point lies strictly inside the zone's largest external contour."""
    contours, _ = cv2.findContours(zone_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 3:
        return False
    return cv2.pointPolygonTest(cnt, (float(point[0]), float(point[1])), False) > 0


def diameter_mm(area_px, ppm=PPM):
    return 2.0 * math.sqrt(area_px / math.pi) / ppm


def process_image(path, predictor, seg_names, classifier, cls_names, postprocess=True):
    img = cv2.imread(path)
    if img is None:
        return []
    h, w = img.shape[:2]

    img_512 = cv2.resize(img, (MASKRCNN_SIZE, MASKRCNN_SIZE), interpolation=cv2.INTER_LINEAR)
    inst = predictor(img_512)["instances"].to("cpu")
    if len(inst) == 0:
        return []
    classes = inst.pred_classes.numpy()
    sx, sy = w / MASKRCNN_SIZE, h / MASKRCNN_SIZE
    boxes = inst.pred_boxes.tensor.numpy() * np.array([sx, sy, sx, sy])
    masks = [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
             for m in inst.pred_masks.numpy()]

    disk_boxes = [b for b, c in zip(boxes, classes) if seg_names[c] == "disk"]
    zones = [m for m, c in zip(masks, classes) if seg_names[c] != "disk"]
    if postprocess:
        zones = [min_enclosing_circle_mask(m) for m in zones]

    rows = []
    for idx, (x1, y1, x2, y2) in enumerate(disk_boxes):
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

        # 60 x 60 disk patch from the disk's bounding box, in RGB as in training
        patch = img[max(0, int(y1)):min(h, int(np.ceil(y2))), max(0, int(x1)):min(w, int(np.ceil(x2)))]
        if patch.size == 0:
            continue
        patch = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB), (PATCH_SIZE, PATCH_SIZE),
                           interpolation=cv2.INTER_LINEAR).astype(np.float32)
        probs = classifier.predict(patch[None], verbose=0)[0]

        dia = NO_ZONE_DIAMETER
        for zone in zones:
            if zone_contains(zone, (cx, cy)):
                dia = diameter_mm(zone.sum())
                break

        rows.append({"Image": os.path.basename(path), "ID": idx,
                     "Class": cls_names[int(np.argmax(probs))],
                     "Confidence": float(np.max(probs)),
                     "Disk_x_px": round(float(cx), 1), "Disk_y_px": round(float(cy), 1),
                     "Diameter_mm": round(dia, 2)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True,
                    help="output folder of train_maskrcnn.py (config.yaml, model_final.pth, class_names.json)")
    ap.add_argument("--weights", help="Mask R-CNN weights (default: model_final.pth in --model-dir)")
    ap.add_argument("--classifier", required=True, help="Keras disk classifier (.keras)")
    ap.add_argument("--images", required=True, help="folder of plate images")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--no-postprocess", action="store_true",
                    help="use the raw masks instead of the minimum enclosing circle")
    ap.add_argument("--out", default="zone_measurements.csv")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: as in config.yaml)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "segmentation"))
    import radial_variance_loss  # noqa: F401  (registers the custom mask head)

    cfg = get_cfg()
    cfg.merge_from_file(os.path.join(args.model_dir, "config.yaml"))
    cfg.MODEL.WEIGHTS = args.weights or os.path.join(args.model_dir, "model_final.pth")
    cfg.INPUT.MIN_SIZE_TEST = MASKRCNN_SIZE
    cfg.INPUT.MAX_SIZE_TEST = MASKRCNN_SIZE
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score_thresh
    if args.device:
        cfg.MODEL.DEVICE = args.device
    predictor = DefaultPredictor(cfg)
    with open(os.path.join(args.model_dir, "class_names.json")) as f:
        seg_names = json.load(f)

    import tensorflow as tf
    classifier = tf.keras.models.load_model(args.classifier)
    names_file = os.path.join(os.path.dirname(os.path.abspath(args.classifier)), "class_names.json")
    if os.path.isfile(names_file):
        with open(names_file) as f:
            cls_names = json.load(f)
    else:
        cls_names = ANTIBIOTIC_CLASS_NAMES

    paths = sorted(p for ext in ("jpg", "jpeg", "png", "JPG", "PNG")
                   for p in glob.glob(os.path.join(args.images, f"*.{ext}")))
    rows = []
    for path in paths:
        print(f"Processing: {os.path.basename(path)}")
        rows.extend(process_image(path, predictor, seg_names, classifier, cls_names,
                                  postprocess=not args.no_postprocess))

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"{len(rows)} disks from {len(paths)} images -> {args.out}")


if __name__ == "__main__":
    main()
