"""Dataset statistics for dataset analysis: images and instances per class and split, size bins, and one figure.

    python dataset_stats.py --data path/to/data.yaml
    python dataset_stats.py --data path/to/data.yaml --splits train val test --imgsz 640

Outputs (in dataset_stats/): class_counts.csv, size_counts.csv, instances_per_class.png (+ .pdf).
Figure: one grouped bar chart, one colour per split (default: train and test), for the classes in the yaml.
Object size is measured as sqrt(w*h) in pixels of the 640x640 network input (tiny < 16, small < 32, medium 32-96, large > 96);
sizes in the original image resolution are also saved."""
import argparse, csv, os, glob
from collections import defaultdict
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--splits", nargs="+", default=["train", "test"], help="splits shown in the figure and tables")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--out", default="dataset_stats")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.data, encoding="utf8"))
root = cfg.get("path", os.path.dirname(os.path.abspath(a.data)))
names = cfg["names"]; names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
BINS = [("tiny (<16)", 0, 16), ("small (16-32)", 16, 32), ("medium (32-96)", 32, 96), ("large (>96)", 96, 1e9)]
os.makedirs(a.out, exist_ok=True)

def label_dir(img_dir):
    return img_dir.replace(os.sep + "images", os.sep + "labels").replace("/images", "/labels")

cls_inst, cls_img, size_cnt, n_img, empty = {}, {}, {}, {}, {}
for sp in a.splits:
    rel = cfg.get(sp)
    if rel is None: raise SystemExit(f"split '{sp}' not in {a.data}")
    img_dir = rel if os.path.isabs(rel) else os.path.join(root, rel)
    ldir = label_dir(img_dir)
    imgs = sorted(p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(img_dir, f"*.{e}")))
    cls_inst[sp] = [0] * len(names); cls_img[sp] = [0] * len(names); size_cnt[sp] = [0] * len(BINS)
    n_img[sp] = len(imgs); empty[sp] = 0
    for p in imgs:
        lp = os.path.join(ldir, os.path.splitext(os.path.basename(p))[0] + ".txt")
        rows = [l.split() for l in open(lp)] if os.path.exists(lp) else []
        rows = [r for r in rows if len(r) >= 5]
        if not rows: empty[sp] += 1; continue
        seen = set()
        for r in rows:
            c = int(float(r[0])); w, h = float(r[3]), float(r[4])
            cls_inst[sp][c] += 1; seen.add(c)
            side = (w * h) ** 0.5 * a.imgsz  # sqrt(area) on the network input
            for k, (_, lo, hi) in enumerate(BINS):
                if lo <= side < hi: size_cnt[sp][k] += 1; break
        for c in seen: cls_img[sp][c] += 1
    print(f"{sp}: {n_img[sp]} images ({empty[sp]} without objects), {sum(cls_inst[sp])} instances")

with open(f"{a.out}/class_counts.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f); w.writerow(["class"] + [f"{s} images" for s in a.splits] + [f"{s} instances" for s in a.splits])
    for i, n in enumerate(names):
        w.writerow([n] + [cls_img[s][i] for s in a.splits] + [cls_inst[s][i] for s in a.splits])
    w.writerow(["all"] + [n_img[s] for s in a.splits] + [sum(cls_inst[s]) for s in a.splits])
with open(f"{a.out}/size_counts.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f); w.writerow(["size bin"] + a.splits)
    for k, (n, _, _) in enumerate(BINS): w.writerow([n] + [size_cnt[s][k] for s in a.splits])

# ---- one figure, one colour per split
colors = ["#2F6DB5", "#E8833A", "#4DA167", "#8E6BBF"]
order = sorted(range(len(names)), key=lambda i: -sum(cls_inst[s][i] for s in a.splits))
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
bw = 0.8 / len(a.splits)
for j, s in enumerate(a.splits):
    xs = [k + (j - (len(a.splits) - 1) / 2) * bw for k in range(len(order))]
    vals = [cls_inst[s][i] for i in order]
    bars = ax.bar(xs, vals, bw, label=f"{s} ({n_img[s]:,} images)", color=colors[j % len(colors)])
    for x, v in zip(xs, vals):
        if v: ax.text(x, v, str(v), ha="center", va="bottom", fontsize=6)
ax.set_xticks(range(len(order))); ax.set_xticklabels([names[i] for i in order], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Instances"); ax.set_title("Instances per category"); ax.legend(frameon=False)
for sd in ("top", "right"): ax.spines[sd].set_visible(False)
ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{a.out}/instances_per_class.png"); fig.savefig(f"{a.out}/instances_per_class.pdf")
print(f"saved to {a.out}/")
