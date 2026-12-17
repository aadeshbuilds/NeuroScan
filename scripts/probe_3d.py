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

if not torch.backends.mps.is_available():
    sys.exit("MPS not available: this probe is about the Mac GPU")
dev = torch.device("mps")
GB = 1e9
print("torch", torch.__version__)


def parity(norm):
    set_seed(0)
    cpu = UNet3D(base=4, norm=norm)
    mps = UNet3D(base=4, norm=norm).to(dev)
    mps.load_state_dict(cpu.state_dict())
    x = torch.randn(2, 4, 32, 32, 32)
    y = torch.randint(0, 4, (2, 32, 32, 32))
    crit = DiceCELoss()
    cpu.train()
    mps.train()
    l_cpu = crit(cpu(x), y)
    l_cpu.backward()
    l_mps = crit(mps(x.to(dev)), y.to(dev))
    l_mps.backward()
    worst, where, missing = 0.0, None, 0
    for (name, p), q in zip(cpu.named_parameters(), mps.parameters()):
        if q.grad is None:
            missing += 1
            continue
        a, b = p.grad, q.grad.cpu()
        rel = float((a - b).norm() / (a.norm() + 1e-12))
        if rel > worst:
            worst, where = rel, name
    print(f"  norm={norm:8s} loss cpu {l_cpu.item():.6f} mps {l_mps.item():.6f} | worst relative gradient "
          f"difference {worst:.2e} ({where}) | params without MPS gradient: {missing}")


print("\npart 1: CPU vs MPS, 3D U-Net base 4, input (2, 4, 32, 32, 32), train mode")
for norm in ("instance", "batch"):
    try:
        parity(norm)
    except Exception as e:
        print(f"  norm={norm}: FAILED: {type(e).__name__}: {str(e)[:300]}")


def clear():
    gc.collect()
    torch.mps.empty_cache()


def probe(base, patch, batch):
    set_seed(0)
    model = UNet3D(base=base, norm="instance").to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    crit = DiceCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(batch, 4, patch, patch, patch, device=dev)
    y = torch.randint(0, 4, (batch, patch, patch, patch), device=dev)
    model.train()

    def step(measure=False):
        opt.zero_grad(set_to_none=True)
        torch.mps.synchronize()
        t0 = time.time()
        loss = crit(model(x), y)
        held = None
        if measure:
            torch.mps.synchronize()
            held = torch.mps.current_allocated_memory()
        loss.backward()
        opt.step()
        torch.mps.synchronize()
        return time.time() - t0, float(loss.item()), held

    step()                                                  # warm-up
    times = [step()[0] for _ in range(3)]
    _, last_loss, held_fwd = step(measure=True)
    return {"params": n_params, "step_s": statistics.median(times), "held_fwd": held_fwd,
            "held_end": torch.mps.current_allocated_memory(),
            "driver": torch.mps.driver_allocated_memory(), "finite": math.isfinite(last_loss)}


print("\npart 2: one training step, 3D U-Net, instance norm, DiceCE, Adam (median of 3 timed steps)")
CONFIGS = [(8, 64, 1), (16, 64, 1), (16, 96, 1), (16, 96, 2), (16, 128, 1)]
LIMIT_GB = 6.0
ratios = []
for base, patch, batch in CONFIGS:
    unit = batch * patch ** 3 * base
    tag = f"base {base:2d} | patch {patch:3d}^3 | batch {batch}"
    if ratios:
        pred = max(ratios) * unit / GB
        if pred > LIMIT_GB:
            print(f"  {tag} | skipped: predicted {pred:.1f} GB held after forward (limit {LIMIT_GB} GB)")
            continue
    try:
        r = probe(base, patch, batch)
    except Exception as e:
        print(f"  {tag} | FAILED: {type(e).__name__}: {str(e)[:300]}")
        clear()
        continue
    ratios.append(r["held_fwd"] / unit)
    print(f"  {tag} | params {r['params']:,} | step {r['step_s']:.2f} s ({r['step_s'] / batch:.2f} s per patch)"
          f" | held after forward {r['held_fwd'] / GB:.2f} GB | after step {r['held_end'] / GB:.2f} GB"
          f" | driver reserved {r['driver'] / GB:.2f} GB | loss finite: {r['finite']}")
    clear()

print("\nnotes: 'held after forward' = weights + optimizer state + input + saved activations at that moment;"
      " backward needs extra temporary memory on top, so the true peak is higher."
      " 'driver reserved' is reserved memory, not usage.")
