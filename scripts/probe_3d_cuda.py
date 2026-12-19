from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gc
import math
import statistics
import time
import torch
from src.models.unet3d import UNet3D
from src.training.losses import DiceCELoss
from src.training.trainer import set_seed

if not torch.cuda.is_available():
    sys.exit("CUDA not available: run this on a GPU machine")
dev = torch.device("cuda:0")
GB = 1e9
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), "| cuda", torch.version.cuda,
      "| cudnn.benchmark", torch.backends.cudnn.benchmark)


def probe(base, patch, batch, amp):
    set_seed(0)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = UNet3D(base=base, norm="instance").to(dev)
    crit = DiceCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x = torch.randn(batch, 4, patch, patch, patch, device=dev)
    y = torch.randint(0, 4, (batch, patch, patch, patch), device=dev)
    model.train()

    def step():
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        return time.time() - t0, float(loss.item())

    step()
    step()                                              # two warm-up steps (kernel selection, caching)
    res = [step() for _ in range(5)]
    out = {"step_s": statistics.median(t for t, _ in res),
           "peak_gb": torch.cuda.max_memory_allocated() / GB,
           "finite": all(math.isfinite(l) for _, l in res), "loss": res[-1][1]}
    del model, opt, scaler, x, y
    return out


print("\none training step, 3D U-Net base 16, instance norm, DiceCE, Adam (median of 5 timed steps)")
CONFIGS = [(96, 1, False), (96, 1, True), (96, 2, False), (96, 2, True), (128, 1, True), (128, 2, True)]
for patch, batch, amp in CONFIGS:
    tag = f"patch {patch:3d}^3 | batch {batch} | {'fp16 autocast' if amp else 'fp32         '}"
    try:
        r = probe(16, patch, batch, amp)
    except torch.OutOfMemoryError:
        print(f"  {tag} | OUT OF MEMORY")
        gc.collect()
        torch.cuda.empty_cache()
        continue
    print(f"  {tag} | step {r['step_s']:.2f} s ({r['step_s'] / batch:.2f} s per patch) | "
          f"peak memory {r['peak_gb']:.2f} GB | loss {r['loss']:.3f} | finite: {r['finite']}")
print("\npeak memory = torch.cuda.max_memory_allocated (tensors only; the CUDA context adds a few hundred MB).")
