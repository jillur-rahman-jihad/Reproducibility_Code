#!/usr/bin/env python3
"""
Train and evaluate Mask R-CNN (Detectron2, R50-FPN 3x) for antibiotic disks and
inhibition zones, with either the standard BCE mask loss or BCE + radial variance.

Settings (same for both losses):
    backbone      COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x (COCO-pretrained)
    input         resized to 512 x 512 for training and testing
    augmentation  random scaling (0.8-1.2), rotation by 0/90/180/270 degrees,
                  horizontal and vertical flips (p = 0.5 each)
    solver        batch 4, base LR 0.00025, 12,000 iterations
    radial loss   lambda_Rad = 0.1; masks with total probability < 5 contribute zero
    evaluation    COCO AP on the test set, identical for both losses
    mask format   bitmask
    GPU           NVIDIA Tesla T4 (TORCH_CUDA_ARCH_LIST = 7.5)

Usage
    export ROBOFLOW_API_KEY=...          # only needed to download the dataset
    python train_maskrcnn.py --loss bce    --seed 9
    python train_maskrcnn.py --loss radial --seed 9 --lambda-rad 0.1
    python train_maskrcnn.py --loss radial --seed 9 --dataset-dir path/to/coco_export

The nine-seed comparison uses seeds 1-9 for both losses.
"""
import argparse
import copy
import json
import os
from collections import defaultdict

import pandas as pd

import detectron2.data.transforms as T
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import (DatasetCatalog, DatasetMapper, MetadataCatalog,
                             build_detection_test_loader, build_detection_train_loader)
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.utils.env import seed_all_rng

import radial_variance_loss  # noqa: F401  (registers MaskHeadRadialVariance)
from radial_variance_loss import MaskHeadRadialVariance

ROBOFLOW_WORKSPACE = "antibiotic"
ROBOFLOW_PROJECT = "thesis-work-ohtre"
ROBOFLOW_VERSION = 12


def download_dataset():
    from roboflow import Roboflow
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY, or pass --dataset-dir with a COCO export.")
    rf = Roboflow(api_key=key)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    return project.version(ROBOFLOW_VERSION).download("coco").location


def clean_annotations(ann_file, output_path):
    """Drop the Roboflow parent category 'zone' and any category without instances."""
    with open(ann_file) as f:
        data = json.load(f)
    counts = defaultdict(int)
    for ann in data["annotations"]:
        counts[ann["category_id"]] += 1
    remove = {c["id"] for c in data["categories"] if c["name"] == "zone" or counts[c["id"]] == 0}
    cleaned = copy.deepcopy(data)
    cleaned["categories"] = [c for c in data["categories"] if c["id"] not in remove]
    cleaned["annotations"] = [a for a in data["annotations"] if a["category_id"] not in remove]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(cleaned, f)
    return cleaned


def register(name, ann_file, img_dir, class_names):
    if name in DatasetCatalog.list():
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)
    register_coco_instances(name, {}, ann_file, img_dir)
    MetadataCatalog.get(name).thing_classes = class_names


class Trainer(DefaultTrainer):
    @classmethod
    def build_train_loader(cls, cfg):
        augs = [
            T.Resize(shape=(512, 512)),
            T.ResizeScale(min_scale=0.8, max_scale=1.2, target_height=512, target_width=512),
            T.FixedSizeCrop(crop_size=(512, 512), pad=True, seg_pad_value=0),
            T.RandomRotation(angle=[0, 90, 180, 270], sample_style="choice"),
            T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
            T.RandomFlip(prob=0.5, horizontal=False, vertical=True),
        ]
        mapper = DatasetMapper(cfg, is_train=True, augmentations=augs, use_instance_mask=True)
        return build_detection_train_loader(cfg, mapper=mapper)


def build_cfg(args, num_classes, train_name, test_name):
    cfg = get_cfg()
    config_file = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    cfg.merge_from_file(model_zoo.get_config_file(config_file))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_file)
    cfg.MODEL.ROI_MASK_HEAD.NAME = (
        "MaskHeadRadialVariance" if args.loss == "radial" else "MaskRCNNConvUpsampleHead")
    cfg.INPUT.MIN_SIZE_TRAIN = (512,)
    cfg.INPUT.MAX_SIZE_TRAIN = 512
    cfg.INPUT.MIN_SIZE_TEST = 512
    cfg.INPUT.MAX_SIZE_TEST = 512
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.DATASETS.TRAIN = (train_name,)
    cfg.DATASETS.TEST = (test_name,)
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.SOLVER.IMS_PER_BATCH = 4
    cfg.SOLVER.BASE_LR = 0.00025
    cfg.SOLVER.MAX_ITER = 12000
    cfg.SEED = args.seed
    cfg.OUTPUT_DIR = args.output_dir
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loss", choices=["bce", "radial"], required=True)
    ap.add_argument("--lambda-rad", type=float, default=0.1)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dataset-dir", help="Roboflow COCO export with train/ and test/ folders")
    ap.add_argument("--output-dir")
    ap.add_argument("--eval-score-thresh", type=float, default=0.05,
                    help="detection score threshold for the COCO evaluation (default 0.05, both losses)")
    args = ap.parse_args()
    args.output_dir = args.output_dir or f"output_{args.loss}_seed{args.seed}"
    os.makedirs(args.output_dir, exist_ok=True)

    seed_all_rng(args.seed)
    MaskHeadRadialVariance.lambda_rad = args.lambda_rad

    root = args.dataset_dir or download_dataset()
    ann_dir = os.path.join(args.output_dir, "clean_annotations")
    train = clean_annotations(os.path.join(root, "train", "_annotations.coco.json"),
                              os.path.join(ann_dir, "train_clean.json"))
    clean_annotations(os.path.join(root, "test", "_annotations.coco.json"),
                      os.path.join(ann_dir, "test_clean.json"))
    class_names = [c["name"] for c in train["categories"]]
    with open(os.path.join(args.output_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    register("ast_train", os.path.join(ann_dir, "train_clean.json"), os.path.join(root, "train"), class_names)
    register("ast_test", os.path.join(ann_dir, "test_clean.json"), os.path.join(root, "test"), class_names)

    cfg = build_cfg(args, len(class_names), "ast_train", "ast_test")
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        f.write(cfg.dump())

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

    trainer.model.roi_heads.box_predictor.test_score_thresh = args.eval_score_thresh
    evaluator = COCOEvaluator("ast_test", output_dir=args.output_dir)
    loader = build_detection_test_loader(cfg, "ast_test")
    results = inference_on_dataset(trainer.model, loader, evaluator)
    with open(os.path.join(args.output_dir, "coco_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    row = {"loss": args.loss, "lambda_rad": args.lambda_rad if args.loss == "radial" else 0.0,
           "seed": args.seed, "eval_score_thresh": args.eval_score_thresh}
    for task in ("bbox", "segm"):
        for k, v in results.get(task, {}).items():
            row[f"{task}_{k}"] = v
    pd.DataFrame([row]).to_csv(os.path.join(args.output_dir, "results.csv"), index=False)
    print(pd.DataFrame([row]).T)


if __name__ == "__main__":
    main()
