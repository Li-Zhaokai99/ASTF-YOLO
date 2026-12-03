"""Layer-by-layer summary of an ASTF-YOLO model (.pt weights or .yaml config).
    python model_summary.py weights/best.pt
    python model_summary.py configs/full_astfyolo.yaml --imgsz 640 --detail --save summary.txt
Prints: index | from | module | params | output shape, parameter share per module type, ASTF settings, strides, GFLOPs.
Needs the patched ultralytics (python patch_ultralytics.py) so GhostStageV2 / DySample / ASTF can be loaded."""
import argparse
from collections import OrderedDict
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def shape_of(o):
    if isinstance(o, torch.Tensor): return "x".join(map(str, o.shape[1:]))
    if isinstance(o, (list, tuple)): return "[" + ", ".join(shape_of(i) for i in o) + "]"
    if isinstance(o, dict): return "{" + ", ".join(f"{k}:{shape_of(v)}" for k, v in o.items()) + "}"
    return type(o).__name__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="weights/best.pt", help=".pt weights or .yaml config (default: weights/best.pt)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--detail", action="store_true", help="also list the sub-modules inside GhostStageV2 / ASTF / DySample")
    ap.add_argument("--save", default=None, help="write the summary to this text file")
    a = ap.parse_args()

    net = YOLO(a.model).model.float().to(a.device).eval()
    layers = net.model
    out_shapes, hooks = {}, []
    for i, l in enumerate(layers):
        hooks.append(l.register_forward_hook(lambda m, inp, out, i=i: out_shapes.__setitem__(i, shape_of(out))))
    with torch.no_grad():
        net(torch.zeros(1, 3, a.imgsz, a.imgsz, device=a.device))
    for h in hooks: h.remove()

    lines = []
    P = lines.append
    P(f"Model: {a.model}   input: 1x3x{a.imgsz}x{a.imgsz}")
    P(f"{'idx':>3}  {'from':<12} {'module':<34} {'params':>10}  output shape")
    P("-" * 100)
    by_type = OrderedDict()
    for i, l in enumerate(layers):
        n = sum(p.numel() for p in l.parameters())
        name = type(l).__name__
        by_type[name] = by_type.get(name, 0) + n
        frm = str(l.f)
        P(f"{i:>3}  {frm:<12} {name:<34} {n:>10,}  {out_shapes.get(i, '')}")
        if a.detail and name in ("GhostStageV2", "ASTF", "DySample"):
            for sn, sm in l.named_children():
                P(f"{'':>3}  {'':<12}   └ {sn:<30} {sum(p.numel() for p in sm.parameters()):>10,}  {type(sm).__name__}")
        if name == "ASTF":
            P(f"{'':>3}  {'':<12}   └ ASTF mode={l.mode}, k={l.k}")
    total = sum(p.numel() for p in net.parameters())
    P("-" * 100)
    P(f"Total: {len(layers)} layers | {total:,} parameters ({total/1e6:.2f} M) | {get_flops(net, a.imgsz):.1f} GFLOPs @ {a.imgsz}")
    P(f"Strides: {net.stride.tolist()}   classes: {len(net.names)}")
    P(f"Names: {list(net.names.values())}")
    P("")
    P("Parameter share by module type:")
    for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]):
        if v: P(f"  {k:<28} {v:>11,}  {100*v/total:5.1f}%")
    text = "\n".join(lines)
    print(text)
    if a.save: open(a.save, "w", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
