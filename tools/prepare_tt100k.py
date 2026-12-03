"""Turns the flat TT100K folder (xxx.jpg + xxx.txt YOLO labels + labels.txt class names) into a YOLO dataset
with a train/val split and writes the data yaml used by train.py.
    python prepare_tt100k.py --src path/to/TT100K --out datasets/tt100k --val 0.2
"""
import argparse, os, random, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", default="datasets/tt100k")
ap.add_argument("--val", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

names = [l.strip() for l in open(os.path.join(a.src, "labels.txt"), encoding="utf8") if l.strip()]
names = [n.replace("No stoping", "No stopping") for n in names]  # typo in labels.txt
imgs = sorted(f for f in os.listdir(a.src) if f.lower().endswith((".jpg", ".jpeg", ".png")))
pairs = [(f, os.path.splitext(f)[0] + ".txt") for f in imgs if os.path.exists(os.path.join(a.src, os.path.splitext(f)[0] + ".txt"))]
random.Random(a.seed).shuffle(pairs)
# keep at least one image with objects in val
n_val = max(1, round(len(pairs) * a.val))
lab = lambda t: os.path.getsize(os.path.join(a.src, t)) > 0
val = pairs[:n_val]
if not any(lab(t) for _, t in val):
    k = next((i for i, (_, t) in enumerate(pairs) if lab(t)), None)
    if k is not None: pairs[0], pairs[k] = pairs[k], pairs[0]; val = pairs[:n_val]
train = pairs[n_val:]
out = os.path.abspath(a.out)
for sp, items in (("train", train), ("val", val)):
    os.makedirs(f"{out}/images/{sp}", exist_ok=True); os.makedirs(f"{out}/labels/{sp}", exist_ok=True)
    for im, tx in items:
        shutil.copy(os.path.join(a.src, im), f"{out}/images/{sp}/{im}")
        shutil.copy(os.path.join(a.src, tx), f"{out}/labels/{sp}/{tx}")
with open(f"{out}/data.yaml", "w", encoding="utf8") as f:
    f.write(f"path: {out.replace(chr(92), '/')}\ntrain: images/train\nval: images/val\ntest: images/val\nnc: {len(names)}\nnames:\n")
    f.writelines(f"  {i}: {n}\n" for i, n in enumerate(names))
print(f"{len(train)} train / {len(val)} val images, {len(names)} classes -> {out}/data.yaml")
