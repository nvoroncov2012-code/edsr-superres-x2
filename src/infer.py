"""Single-image EDSR ×2 super-resolution.

Loads a trained checkpoint and upscales one image (or a folder) by 2x.

Usage:
    python src/infer.py --ckpt checkpoints/edsr_x2_perceptual.pth \
        --input photo.jpg --output photo_x2.png [--fp16] [--tile 512]

Large images are processed in overlapping tiles to bound VRAM; the seams are
blended so the result is indistinguishable from a whole-image pass.
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image

from model import EDSR

SCALE = 2


def load_model(ckpt_path, device, dtype):
    model = EDSR(num_channels=3, num_features=64, num_blocks=16, scale=SCALE).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model.to(device=device, dtype=dtype)


@torch.no_grad()
def upscale(model, img, device, dtype, tile=0, overlap=16):
    """img: HxWx3 float32 [0,1] -> 2H x 2W x 3 float32 [0,1]."""
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    if tile <= 0:
        out = model(t)
        return out.squeeze(0).clamp(0, 1).float().permute(1, 2, 0).cpu().numpy()

    _, _, h, w = t.shape
    out = torch.zeros(1, 3, h * SCALE, w * SCALE, device=device, dtype=torch.float32)
    weight = torch.zeros_like(out)
    step = tile - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            y2, x2 = min(y + tile, h), min(x + tile, w)
            y1, x1 = max(y2 - tile, 0), max(x2 - tile, 0)
            patch = model(t[:, :, y1:y2, x1:x2]).float()
            out[:, :, y1 * SCALE:y2 * SCALE, x1 * SCALE:x2 * SCALE] += patch
            weight[:, :, y1 * SCALE:y2 * SCALE, x1 * SCALE:x2 * SCALE] += 1
    out = (out / weight).squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return out


def process(model, in_path, out_path, device, dtype, tile):
    img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.float32) / 255.0
    sr = upscale(model, img, device, dtype, tile=tile)
    Image.fromarray((sr * 255).astype(np.uint8)).save(out_path)
    print(f"{in_path}  {img.shape[1]}x{img.shape[0]} -> {sr.shape[1]}x{sr.shape[0]}  ->  {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--output", required=True, help="output file or folder")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--tile", type=int, default=0, help="tile size in px (0 = whole image)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if args.fp16 else torch.float32
    model = load_model(args.ckpt, device, dtype)
    print(f"device={device} dtype={dtype}")

    if os.path.isdir(args.input):
        os.makedirs(args.output, exist_ok=True)
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        for f in sorted(os.listdir(args.input)):
            if os.path.splitext(f)[1].lower() in exts:
                base = os.path.splitext(f)[0]
                process(model, os.path.join(args.input, f),
                        os.path.join(args.output, f"{base}_x2.png"), device, dtype, args.tile)
    else:
        process(model, args.input, args.output, device, dtype, args.tile)


if __name__ == "__main__":
    main()
