"""Installs the ASTF-YOLO modules into the installed (or a local copy of) ultralytics==8.3.0.
   python patch_ultralytics.py                # patches the ultralytics package that `import ultralytics` finds
   python patch_ultralytics.py path/to/ultralytics
Steps: (1) copy blocks.py to ultralytics/nn/blocks.py, (2) import it in tasks.py,
(3) add parse_model branches for GhostStageV2 / DySample / ASTF, (4) copy yaml configs to ultralytics/cfg/models/11/."""
import os, re, shutil, sys
here = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1: U = sys.argv[1]
else:
    import ultralytics; U = os.path.dirname(ultralytics.__file__)
shutil.copy(os.path.join(here, "blocks.py"), os.path.join(U, "nn", "blocks.py"))
tp = os.path.join(U, "nn", "tasks.py"); s = open(tp, encoding="utf8").read()
if "ASTF-Net" not in s:
    s = s.replace("import torch.nn as nn\n", "import torch.nn as nn\n\nfrom ultralytics.nn.blocks import *  # ASTF-Net: GhostModuleV2 / GhostStageV2 / DySample / ASTF\n", 1)
    new = '''        elif m is GhostStageV2:  # ASTF-Net: args [c2, n, kernel, ratio, dw, stride, mode]
            c1, c2 = ch[f], make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m is DySample:  # ASTF-Net: args [scale, style]
            c2 = ch[f]
            args = [c2, *args]
        elif m is ASTF:  # ASTF-Net: from=[Fd, Fs], args [mode, k, r]
            c2 = ch[f[1]]
            args = [ch[f[0]], ch[f[1]], *args]
        elif m is AIFI:
'''
    assert "        elif m is AIFI:\n" in s
    s = s.replace("        elif m is AIFI:\n", new, 1)
    open(tp, "w", encoding="utf8").write(s)
cfg = os.path.join(U, "cfg", "models", "11")
for f in os.listdir(os.path.join(here, "configs")): shutil.copy(os.path.join(here, "configs", f), os.path.join(cfg, f))

# (5) numpy>=2 compatibility: np.trapz was removed in numpy 2.x (ultralytics 8.3.0 still calls it in metrics.py)
import glob
for fp in glob.glob(os.path.join(U, "**", "*.py"), recursive=True):
    t = open(fp, encoding="utf8").read()
    if "np.trapz(" in t:
        open(fp, "w", encoding="utf8").write(t.replace("np.trapz(", "(np.trapezoid if hasattr(np, 'trapezoid') else np.trapz)("))
        print("numpy2 fix applied to", os.path.relpath(fp, U))
print("patched", U)
