"""Params / GFLOPs / latency / peak memory / throughput for any config or weight file.
    python benchmark.py configs/full_astfyolo.yaml --device 0
    python benchmark.py runs/train/astf_yolo_s0/weights/best.pt --device 0 --half"""
import argparse, time, torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--device", default="0")
    ap.add_argument("--half", action="store_true"); ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda:" + a.device if a.device.isdigit() and torch.cuda.is_available() else "cpu")
    net = YOLO(a.model).model.to(dev).eval()
    params = sum(p.numel() for p in net.parameters()) / 1e6
    gflops = get_flops(net, a.imgsz)
    x = torch.zeros(a.batch, 3, a.imgsz, a.imgsz, device=dev)
    if a.half and dev.type == "cuda": net, x = net.half(), x.half()
    with torch.no_grad():
        for _ in range(50): net(x)  # warm-up
        if dev.type == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for _ in range(a.iters): net(x)
        if dev.type == "cuda": torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / a.iters
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else float("nan")
    print(f"params {params:.2f} M | GFLOPs {gflops:.1f} | latency {dt*1e3:.2f} ms (batch {a.batch}, {'fp16' if a.half else 'fp32'}, "
          f"model forward only, no NMS) | throughput {a.batch/dt:.1f} img/s | peak mem {mem:.0f} MiB")
