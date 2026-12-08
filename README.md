# Code for: Automated Inhibition Zone Instance Segmentation and Measurement via Geometry-Guided Mask R-CNN in Kirby-Bauer Testing

This folder contains the code to train the models and to measure inhibition zones with them. It also contains the scripts for the independent human reference, the EUCAST interpretation and the paired statistics.

## Contents

| Folder | File | Purpose |
|---|---|---|
| `segmentation/` | `train_maskrcnn.py` | Train and evaluate Mask R-CNN with the BCE loss or BCE + radial variance loss |
| | `radial_variance_loss.py` | The radial variance loss (Eqs 3–7) and the Detectron2 mask head for Eq 8 |
| `classification/` | `train_classifier.py` | Train and evaluate the disk classifiers: baseline CNN, ResNet50, VGG16 and ConvNeXt-Tiny |
| `measurement/` | `measure_zones.py` | Full pipeline (Algorithm 1): loads both trained models and, for each plate image, outputs each disk's antibiotic and zone diameter in mm |
| `reference_standard/` | `disk_marker.py` | Mark disks and zone type (regular, irregular, overlapping) on plate images |
| | `zone_measure.py` | Blinded manual measurement of zone diameters by each observer |
| `analysis/` | `eucast_ast.py` | EUCAST S/I/R interpretation, categorical agreement and error rates |
| | `paired_overlap.py` | Paired comparison of methods on overlapping and non-overlapping zones (plate-level cluster bootstrap) |
| `loss_analysis/` | `rv_loss_check.py` | Numerical checks of the radial variance loss (S1 Appendix) |

## Environments

There are two separate environments, as in the original runs.

**Segmentation and measurement** (Kaggle, Python 3.13.16, NVIDIA Tesla T4):
1. Install PyTorch 2.11.0 for your CUDA version from pytorch.org.
2. Build Detectron2 0.6 from source:
   ```
   TORCH_CUDA_ARCH_LIST="7.5" pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
   ```
3. Install the rest:
   ```
   pip install -r requirements_segmentation.txt
   ```

**Classification** (Kaggle, Python 3.13, TensorFlow with Keras 3):
```
pip install -r requirements_classification.txt
```

**Reference standard and analysis:**
```
pip install -r requirements_analysis.txt
```

## Data

The plate images come from the public Dryad dataset cited in the manuscript.

- **Segmentation:** the annotated plates are a Roboflow COCO export (workspace `antibiotic`, project `thesis-work-ohtre`, version 12), with `train/` and `test/` folders. Pass a local copy with `--dataset-dir`. To download it instead, set the `ROBOFLOW_API_KEY` environment variable.
- **Classification:** the cropped disks are Kaggle datasets:
  - real disks of the 177 development plates: `anuragh22/jjkjkk`, folder `Disks`;
  - real and GAN-generated disks: `anuragh22/fgfgffg`, folder `Disks copy 2` (the GAN-generated disks are the files that are not in the real-disk folder);
  - test set, real disks of the 45 test plates: `anuragh22/gugguugu`, folder `Outputtest`.

  Local folders can be passed with `--real-dir`, `--synthetic-dir` and `--test-dir`. Each folder has one subfolder per antibiotic class.

## Steps

```
# 1. Segmentation: both losses, seeds 1-9
cd segmentation
for s in 1 2 3 4 5 6 7 8 9; do
  python train_maskrcnn.py --loss bce    --seed $s --dataset-dir DATA
  python train_maskrcnn.py --loss radial --seed $s --dataset-dir DATA --lambda-rad 0.1
done

# 2. Disk classifiers, and the synthetic-data ablation
cd ../classification
python train_classifier.py --model baseline
python train_classifier.py --model baseline --real-only
python train_classifier.py --model resnet50
python train_classifier.py --model vgg16
python train_classifier.py --model convnexttiny

# 3. Zone measurement on the test images
cd ../measurement
python measure_zones.py --model-dir ../segmentation/output_radial_seed9 --images DATA/test \
    --classifier ../classification/output_baseline/best_model_baseline.keras --out zone_measurements.csv
python measure_zones.py --model-dir ../segmentation/output_radial_seed9 --images DATA/test \
    --classifier ../classification/output_baseline/best_model_baseline.keras \
    --no-postprocess --out zone_measurements_raw.csv

# 4. Independent human reference (run once per observer)
cd ../reference_standard
python disk_marker.py IMAGES
python zone_measure.py IMAGES --annotator A1

# 5. EUCAST interpretation and paired statistics
cd ../analysis
python eucast_ast.py --tables TABLES --pred minencno.csv --out ast_results
python paired_overlap.py common_samples.csv MINENC=minencno.csv YOLOv11m=yolono.csv \
    FasterRCNN=fastno.csv Hough=houghno.csv MaskRCNN_noPP=maskno.csv

# 6. Radial variance loss checks (S1 Appendix)
cd ../loss_analysis
python rv_loss_check.py
```

## Settings

**Mask R-CNN** (`segmentation/train_maskrcnn.py`):

| Setting | Value |
|---|---|
| Model | Detectron2 `mask_rcnn_R_50_FPN_3x`, COCO-pretrained |
| Input size | 512 × 512 (training and testing) |
| Augmentation | Random scaling (0.8–1.2); rotation by 0°, 90°, 180° or 270°; horizontal and vertical flips, p = 0.5 each |
| Batch size | 4 |
| Base learning rate | 0.00025 |
| Iterations | 12,000 |
| Mask format | Bitmask |
| Mask loss | BCE, or BCE + λ<sub>Rad</sub> L<sub>Rad</sub> with λ<sub>Rad</sub> = 0.1 and ε = 10<sup>−6</sup>; masks with total probability below 5 contribute zero to L<sub>Rad</sub> |
| Seeds | 1–9 |
| Evaluation | COCO AP on the test set, with the same settings for both losses |

**Disk classifiers** (`classification/train_classifier.py`):

| Setting | Value |
|---|---|
| Input | 60 × 60 RGB disk crops, upsampled to 128 × 128 for the baseline CNN and to 224 × 224 for the pretrained backbones |
| Baseline CNN | Conv 32–64–128 (3 × 3, ReLU) each with max pooling, then Dense 128 (ReLU) and softmax |
| Pretrained models | ResNet50, VGG16 or ConvNeXt-Tiny (ImageNet weights, frozen), then global average pooling, Dense 128 (ReLU) and softmax |
| Split | Real development disks split at random, at the disk level, into training (80%) and validation (20%), seed 123; GAN-generated disks added to the training portion only |
| Augmentation | Random horizontal and vertical flips; random rotation, factor 0.2; random scaling, zoom factor 0.1 |
| Optimizer | Adam (Keras defaults), sparse categorical cross-entropy |
| Batch size / epochs | 32 / 200 |
| Checkpoint | Highest validation accuracy; the test set is evaluated once with that checkpoint |
| Seed | 123 (Python, NumPy, TensorFlow) |

**Measurement** (`measurement/measure_zones.py`):

| Setting | Value |
|---|---|
| Segmentation input | Image resized to 512 × 512; masks resized back to the original size (nearest neighbour) |
| Confidence threshold | `--score-thresh` (default 0.5) |
| Refinement | Each inhibition-zone mask: minimum enclosing circle of the largest external contour (OpenCV `findContours`), drawn as a filled mask |
| Disk classification | Region inside the disk's bounding box, cropped from the original image and resized to 60 × 60 |
| Disk–zone matching | The zone whose outline contains the disk centre |
| Diameter | D = (2 / ppm) · √(A / π), where A is the number of pixels in the zone mask and ppm = 8.5 px/mm (1,024 × 1,024 images); a disk with no zone is reported as 6.0 mm |

## Notes on reproducibility

- Detectron2 training on a GPU is not bit-for-bit deterministic, even with a fixed seed. Repeated runs therefore give slightly different values. The nine-seed design is meant to capture exactly this variation.
- `train_maskrcnn.py` seeds Python, NumPy and PyTorch with `--seed` before training.
