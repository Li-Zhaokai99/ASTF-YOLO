# ASTF-YOLO

Code for **"Seeing the Small Signs: A Detail-Aware Adaptive Fusion Network for Small Traffic Sign Detection"**.

ASTF-YOLO is built on YOLO11s. It uses GhostNetV2 blocks in the backbone, DySample for neck upsampling, an additional
P2 (160×160) detection branch, and the **Adaptive Small-Target Fusion (ASTF)** module, which merges the deep and shallow
streams at P2 with a gate conditioned on a local-deviation saliency prior.

## Installation
This repository does not redistribute Ultralytics. It patches an installed `ultralytics==8.3.0`.
```
pip install -r requirements.txt        # install a CUDA build of torch from pytorch.org first if you have a GPU
python patch_ultralytics.py            # adds blocks.py, registers the modules in tasks.py, copies the configs
```
The patch script (i) copies `blocks.py` to `ultralytics/nn/blocks.py`, (ii) imports it in `ultralytics/nn/tasks.py`,
(iii) adds `parse_model` branches for `GhostStageV2`, `DySample` and `ASTF`, and (iv) copies `configs/*.yaml` to
`ultralytics/cfg/models/11/`. It is safe to run more than once.

## Data
Organise the data in YOLO format (`images/{train,val,test}`, `labels/{train,val,test}`) and edit `data/tt100k.yaml`.
`tools/prepare_tt100k.py` converts the original TT100K annotations; `tools/dataset_stats.py` reports instances per class
and per object size.

## Configurations (`configs/`)
**Full model**
| file | model |
|---|---|
| `full_astfyolo.yaml` | **ASTF-YOLO** (GhostNetV2 + DySample + ASTF at P2 + P2 head) |

**Module ablation** (baseline YOLO11s uses the stock `yolo11s.yaml` from Ultralytics)
| file | model |
|---|---|
| `ablation_exp2_ghostv2.yaml` | YOLO11s + GhostNetV2 |
| `ablation_exp3_ghostv2_dysample.yaml` | + DySample |
| `ablation_exp4_astf_p3p5.yaml` | + ASTF at P3–P5 (placement variant, no P2 head) |

**Fusion-operator study** (YOLO11s + P2 head; only the operator that merges the deep and shallow streams at P2 differs)
| file | variant |
|---|---|
| `fusion_v1_concat.yaml` | V1 concatenation |
| `fusion_v2_concat1x1.yaml` | V2 concatenation + 1×1 convolution |
| `fusion_v3_noprior.yaml` | V3 ASTF gate without the saliency prior |
| `fusion_v4_se.yaml` | V4 SE |
| `fusion_v5_cbam.yaml` | V5 CBAM |
| `fusion_v6_learned.yaml` | V6 learned contrast estimator |
| `fusion_v7_astf.yaml` | V7 ASTF |

## Training and evaluation
All models are trained from scratch with identical settings (640×640, batch 16, SGD, 100 epochs, early-stopping patience 70).
```
python train.py --cfg configs/full_astfyolo.yaml --data data/tt100k.yaml --name astf_yolo_s0 --seed 0
python tools/benchmark.py runs/train/astf_yolo_s0/weights/best.pt --device 0        # params, GFLOPs, latency, memory
python tools/model_summary.py runs/train/astf_yolo_s0/weights/best.pt                # layer-by-layer summary
python predict.py runs/train/astf_yolo_s0/weights/best.pt path/to/images
```
Fusion-operator study (trains every variant, skips finished runs, then evaluates them):
```
python run_table5.py --data data/tt100k.yaml --seeds 0 1 2
```
Results are written to `table5_results.md` and `table5_results.csv`.

## Model weights
Trained weights are not included in the repository.

## Acknowledgements and licences
Built on [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). `DySample` follows the official implementation
(Liu et al., ICCV 2023); GhostNetV2 follows Tang et al., NeurIPS 2022. The code in this repository is released under the MIT licence.

## Citation
Citation details will be added after publication.
