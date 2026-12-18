import numpy as np
import torch


def window_starts(n, patch, stride):
    """Start indices of `patch`-sized windows covering an axis of length n, spread evenly:
    the first at 0 and the last flush with the end (n - patch). If n <= patch: [0] (axis gets padded)."""
    if n <= patch:
        return [0]
    k = int(np.ceil((n - patch) / stride)) + 1
    return sorted({int(round(v)) for v in np.linspace(0, n - patch, k)})


@torch.no_grad()
def sliding_window_predict(model, image, device, patch=96, stride=48, batch_size=2, num_classes=4):
    """image: (C, D, H, W) float32 (a memmap is fine). Returns labels (D, H, W) uint8.
    Windows overlap, softmax probabilities are averaged where they do."""
    image = np.asarray(image)
    if image.ndim != 4:
        raise ValueError(f"image must be (C, D, H, W), got shape {image.shape}")
    if not 0 < stride <= patch:
        raise ValueError(f"need 0 < stride <= patch, got stride={stride}, patch={patch}")
    model.eval()
    _, D, H, W = image.shape

    pads = []
    for n in (D, H, W):
        before = (patch - n) // 2 if n < patch else 0
        after = patch - n - before if n < patch else 0
        pads.append((before, after))
    if any(p != (0, 0) for p in pads):
        vol = np.pad(image, [(0, 0)] + pads, mode="constant")
    else:
        vol = image
    Dp, Hp, Wp = vol.shape[1:]

    starts = [(z0, y0, x0)
              for z0 in window_starts(Dp, patch, stride)
              for y0 in window_starts(Hp, patch, stride)
              for x0 in window_starts(Wp, patch, stride)]
    probs = np.zeros((num_classes, Dp, Hp, Wp), dtype=np.float32)
    counts = np.zeros((Dp, Hp, Wp), dtype=np.float32)

    for i in range(0, len(starts), batch_size):
        chunk = starts[i:i + batch_size]
        batch = np.stack([vol[:, z0:z0 + patch, y0:y0 + patch, x0:x0 + patch] for z0, y0, x0 in chunk])
        xt = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(device)
        p = torch.softmax(model(xt), dim=1).cpu().numpy()          # (n, C, patch, patch, patch)
        for (z0, y0, x0), pi in zip(chunk, p):
            probs[:, z0:z0 + patch, y0:y0 + patch, x0:x0 + patch] += pi
            counts[z0:z0 + patch, y0:y0 + patch, x0:x0 + patch] += 1.0

    if counts.min() == 0:
        raise RuntimeError("some voxels were not covered by any window")
    labels = (probs / counts).argmax(axis=0).astype(np.uint8)
    b0, b1, b2 = pads[0][0], pads[1][0], pads[2][0]
    return labels[b0:b0 + D, b1:b1 + H, b2:b2 + W]
