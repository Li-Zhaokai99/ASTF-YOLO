<h1 align="center">🚦 ASTF-YOLO</h1>
<p align="center"><b>Seeing the Small Signs: A Detail-Aware Adaptive Fusion Network for Small Traffic Sign Detection</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Ultralytics-8.3.0-111F68" alt="Ultralytics">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

---

## 📌 Overview
ASTF-YOLO is a lightweight detector for **small traffic signs**, built on **YOLO11s**. Distant signs occupy only a few pixels, and
the usual concatenation of deep and shallow features discards exactly the fine boundary detail that identifies them.
ASTF-YOLO addresses this with a detail-aware fusion at a high-resolution branch.

## ✨ Key Features
- ✅ **GhostNetV2 backbone**: ghost convolutions with decoupled fully connected (DFC) attention for a lighter, long-range-aware backbone
- ✅ **DySample upsampling**: content-adaptive point sampling instead of fixed nearest-neighbour upsampling in the neck
- ✅ **ASTF module**: Adaptive Small-Target Fusion, a gate conditioned on a local-deviation saliency prior, applied at the P2 branch
- ✅ **Four-scale detection** (P2–P5): an added 160×160 P2 head for tiny, distant signs
- ✅ **Drop-in modules**: each component is a separate file in `astf_yolo/`, ready for use in your own YOLO11 modifications

## 🧩 Repository structure
```
ASTF-YOLO/
├── astf_yolo/            # the modules
│   ├── ghostnetv2.py     #   GhostModuleV2, GhostStageV2
│   ├── dysample.py       #   DySample
│   └── astf.py           #   ASTF (released after the paper is accepted)
├── configs/              # model definitions (yaml)
├── data/tt100k.yaml      # dataset paths and class names
├── tools/                # data preparation, dataset statistics, benchmarking, model summary
├── patch_ultralytics.py  # installs the modules into Ultralytics
├── train.py              # training script
└── predict.py            # inference script
```

## 🛠️ Installation
Follow the steps in order (Python 3.9 or newer is required).

**1. Get the code**
```bash
git clone https://github.com/<your-account>/ASTF-Net.git
cd ASTF-Net
```
(No Git? On the GitHub page click **Code → Download ZIP**, unzip it, and open a terminal in that folder.)

**2. Install Ultralytics 8.3.0 and the requirements.** Either from PyPI:
```bash
pip install -r requirements.txt        # includes ultralytics==8.3.0
```
or directly from the Ultralytics GitHub repository:
```bash
pip install git+https://github.com/ultralytics/ultralytics.git@v8.3.0
pip install -r requirements.txt
```
If you have an NVIDIA GPU, install the CUDA build of PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/).

**3. Patch Ultralytics.** This repository does not redistribute Ultralytics. Instead, one command adds our modules to your installed copy:
```bash
python patch_ultralytics.py
```
It (i) copies the `astf_yolo/` package into `ultralytics/nn/`, (ii) imports it in `ultralytics/nn/tasks.py`, (iii) adds the
`parse_model` branches for `GhostStageV2`, `DySample` and `ASTF`, and (iv) copies `configs/*.yaml` into
`ultralytics/cfg/models/11/`. It is safe to run more than once. After this, our models are built like any other YOLO model:
```python
from ultralytics import YOLO
model = YOLO("configs/ablation_exp3_ghostv2_dysample.yaml")
model.info()
```

## 📂 Data
1. Download TT100K from the [official site](https://cg.cs.tsinghua.edu.cn/traffic-sign/).
2. Convert it to YOLO format: `python tools/prepare_tt100k.py --src path/to/TT100K --out datasets/tt100k`
3. Set the dataset path in `data/tt100k.yaml`.

`tools/dataset_stats.py` reports instances per class and per object size.

## ⚙️ Configurations
| file | model |
|---|---|
| `full_astfyolo.yaml` | 🌟 **ASTF-YOLO** (GhostNetV2 + DySample + ASTF at P2 + P2 head) |
| `ablation_exp2_ghostv2.yaml` | YOLO11s + GhostNetV2 |
| `ablation_exp3_ghostv2_dysample.yaml` | + DySample |
| `ablation_exp4_astf_p3p5.yaml` | + ASTF at P3–P5 (placement variant, no P2 head) |

The baseline is the stock `yolo11s.yaml` from Ultralytics.

## 🚀 Training and evaluation
All models are trained from scratch with identical settings (640×640, batch 16, SGD, 100 epochs, early-stopping patience 70).
```bash
python train.py --cfg configs/full_astfyolo.yaml --data data/tt100k.yaml --name astf_yolo --seed 0
python tools/benchmark.py runs/train/astf_yolo/weights/best.pt --device 0     # params, GFLOPs, latency, memory
python tools/model_summary.py runs/train/astf_yolo/weights/best.pt             # layer-by-layer summary
python predict.py runs/train/astf_yolo/weights/best.pt path/to/images          # inference
```

## 📦 Demo weights
Demo weights trained on TT100K are available on the **[Releases](../../releases)** page. They are intended for checking the pipeline,
not as the final checkpoint.

## 🔓 Release status
The GhostNetV2 and DySample modules, the configurations, the training and evaluation scripts are released now.
The source of the **ASTF module** (`astf_yolo/astf.py`) will be released after the paper is accepted; until then it is a
placeholder, so configurations that contain ASTF cannot be built yet.

## 🙏 Acknowledgements
We sincerely thank the following projects and authors, whose work made our work possible:

- **[Ultralytics](https://github.com/ultralytics/ultralytics)** for the YOLO11 framework (AGPL-3.0) that this work builds on.
- **[DySample](https://github.com/tiny-smart/dysample)** (Liu et al., ICCV 2023) for the dynamic upsampler, which our `DySample` module follows.
- **GhostNetV2** (Tang et al., NeurIPS 2022) for the Ghost module with long-range attention.
- **[TT100K](https://cg.cs.tsinghua.edu.cn/traffic-sign/)** (Zhu et al., CVPR 2016) for the traffic sign dataset.

The code in this repository is released under the MIT licence. Ultralytics and the original implementations remain under their own licences.

## 📖 Citation
Citation details will be added after publication.
