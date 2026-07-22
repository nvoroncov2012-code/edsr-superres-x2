"""Benchmark EDSR ×2 against a bicubic baseline on a folder of HR images.

For each ground-truth image the pipeline is:
    HR  --bicubic /2-->  LR  --model x2-->  SR   (compared against HR)
    HR  --bicubic /2-->  LR  --bicubic x2-> BIC  (baseline, compared against HR)

Reports mean PSNR / SSIM / L1 and per-image FPS, and can dump side-by-side
comparison crops for a few images.

Usage:
    python src/benchmark.py --ckpt checkpoints/edsr_x2_perceptual.pth \
        --hr-dir /path/to/DIV2K_valid_HR --limit 25 --save-crops assets
"""

import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from model import EDSR

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def load_model(ckpt_path, device, dtype):
    model = EDSR(num_channels=3, num_features=64, num_blocks=16, scale=2)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model.to(device=device, dtype=dtype).eval()


def to_tensor(img, device, dtype):
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)


def to_numpy(t):
    return t.squeeze(0).clamp(0, 1).float().permute(1, 2, 0).cpu().numpy()


def metrics(gt, pred):
    return (
        peak_signal_noise_ratio(gt, pred, data_range=1.0),
        structural_similarity(gt, pred, data_range=1.0, channel_axis=-1),
        float(np.mean(np.abs(gt - pred))),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hr-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all images")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--save-crops", default=None, help="dir to dump comparison crops")
    ap.add_argument("--n-crops", type=int, default=3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if args.fp16 else torch.float32
    print(f"device={device} dtype={dtype} ckpt={args.ckpt}")

    model = load_model(args.ckpt, device, dtype)

    files = sorted(f for f in os.listdir(args.hr_dir) if os.path.splitext(f)[1].lower() in EXTS)
    if args.limit:
        files = files[: args.limit]

    agg = {k: [] for k in ("psnr_m", "ssim_m", "l1_m", "psnr_b", "ssim_b", "l1_b", "fps")}
    crop_dir = args.save_crops
    if crop_dir:
        os.makedirs(crop_dir, exist_ok=True)

    for idx, fname in enumerate(files):
        hr = Image.open(os.path.join(args.hr_dir, fname)).convert("RGB")
        w, h = hr.size
        w, h = w - w % 2, h - h % 2          # make divisible by 2
        hr = hr.crop((0, 0, w, h))
        lr = hr.resize((w // 2, h // 2), Image.BICUBIC)

        inp = to_tensor(lr, device, dtype)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            sr = model(inp)
        if device == "cuda":
            torch.cuda.synchronize()
        fps = 1.0 / max(time.time() - t0, 1e-9)

        sr_np = to_numpy(sr)
        bic_np = np.asarray(lr.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
        gt_np = np.asarray(hr, dtype=np.float32) / 255.0

        pm, sm, lm = metrics(gt_np, sr_np)
        pb, sb, lb = metrics(gt_np, bic_np)
        for k, v in zip(agg, (pm, sm, lm, pb, sb, lb, fps)):
            agg[k].append(v)
        print(f"[{idx+1}/{len(files)}] {fname}: model PSNR={pm:.2f} SSIM={sm:.4f} | "
              f"bicubic PSNR={pb:.2f} SSIM={sb:.4f} | {fps:.1f} fps")

        if crop_dir and idx < args.n_crops:
            save_crop(gt_np, bic_np, sr_np, os.path.join(crop_dir, f"compare_{os.path.splitext(fname)[0]}.png"))

    print("\n===== MEAN over", len(files), "images =====")
    print(f"Model  : PSNR={np.mean(agg['psnr_m']):.3f} dB  SSIM={np.mean(agg['ssim_m']):.4f}  "
          f"L1={np.mean(agg['l1_m']):.5f}  {np.mean(agg['fps']):.1f} fps")
    print(f"Bicubic: PSNR={np.mean(agg['psnr_b']):.3f} dB  SSIM={np.mean(agg['ssim_b']):.4f}  "
          f"L1={np.mean(agg['l1_b']):.5f}")
    print(f"Delta  : +{np.mean(agg['psnr_m'])-np.mean(agg['psnr_b']):.2f} dB PSNR, "
          f"+{np.mean(agg['ssim_m'])-np.mean(agg['ssim_b']):.4f} SSIM")


def save_crop(gt, bic, sr, out_path, size=256):
    """Save a 3-panel crop: bicubic | model | ground-truth, from the image centre."""
    h, w = gt.shape[:2]
    y, x = max(0, h // 2 - size // 2), max(0, w // 2 - size // 2)
    panels = [bic, sr, gt]
    labels = ["BICUBIC", "EDSR (ours)", "GROUND TRUTH"]
    crops = [p[y:y + size, x:x + size] for p in panels]
    gap = np.ones((size, 4, 3), dtype=np.float32)
    strip = crops[0]
    for c in crops[1:]:
        strip = np.concatenate([strip, gap, c], axis=1)
    img = Image.fromarray((strip * 255).astype(np.uint8))
    img.save(out_path)
    # also drop a labels sidecar for the README author
    with open(out_path + ".txt", "w") as f:
        f.write(" | ".join(labels))


if __name__ == "__main__":
    main()
