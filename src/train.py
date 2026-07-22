"""Train EDSR ×2 with on-the-fly real-world degradation + optional VGG perceptual loss.

Training recipe (this is what produced the shipped checkpoints):
  * Data: HDF5 file with paired LR/HR crops (keys 'X' and 'Y', uint8 or float).
  * Each HR crop is augmented (flip / 90° rotations) and its LR twin gets ONE
    random degradation from a bank (JPEG, gaussian/S&P noise, blur, motion blur,
    downscale, repeated compression). Degradation is applied to LR *only*, which
    is why validation PSNR (clean inputs) runs well above train PSNR.
  * Loss: L1 + 0.1 * VGG19 perceptual. Set PERCEPT = 0 for a pure-L1 phase.
  * Two-phase: run pure L1 to convergence, then resume — the script auto-loads
    the latest checkpoint, drops the LR to 5e-5 and continues. Turning on the
    perceptual term for the final epochs trades ~0.2 dB PSNR for visible sharpness.

Usage:
    python src/train.py --h5 data/pairs.h5 --out-dir runs/edsr --epochs 70
"""

import argparse
import logging
import os

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset, random_split
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from tqdm import tqdm

from model import EDSR


# --------------------------------------------------------------------------- #
# Perceptual loss (VGG19 feature-space L1)
# --------------------------------------------------------------------------- #
class PerceptualLoss(nn.Module):
    def __init__(self, layers=(3, 8, 17, 26)):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg, self.layers = vgg, set(layers)
        self.criterion = nn.L1Loss()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _feats(self, x):
        x = (x - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.layers:
                feats.append(x)
        return feats

    def forward(self, pred, target):
        return sum(self.criterion(p, t) for p, t in zip(self._feats(pred), self._feats(target)))


# --------------------------------------------------------------------------- #
# Degradation bank (numpy uint8, [0,255])
# --------------------------------------------------------------------------- #
def _jpeg(img, q):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _gauss_noise(img, sigma):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _salt_pepper(img, sp=0.01):
    out = img.copy()
    n = int(sp * img.shape[0] * img.shape[1])
    for val in (255, 0):
        ys = np.random.randint(0, img.shape[0], n)
        xs = np.random.randint(0, img.shape[1], n)
        out[ys, xs, :] = val
    return out


def _blur(img, k):
    k = int(k) | 1
    return cv2.GaussianBlur(img, (k, k), 0)


def _motion_blur(img, k):
    k = int(k)
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kern)


def _downscale(img, f):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _recompress(img, rounds):
    for _ in range(int(rounds)):
        img = _jpeg(img, 30)
        if img is None:
            break
    return img


DEGRADATIONS = [
    lambda x: x,
    lambda x: _jpeg(x, np.random.randint(30, 70)),
    lambda x: _gauss_noise(x, np.random.uniform(3, 8)),
    lambda x: _salt_pepper(x, np.random.uniform(0.005, 0.02)),
    lambda x: _blur(x, np.random.choice([7, 9, 11, 13])),
    lambda x: _motion_blur(x, np.random.choice([5, 7, 9])),
    lambda x: _downscale(x, np.random.uniform(0.25, 0.4)),
    lambda x: _recompress(x, np.random.randint(2, 5)),
]


def random_degrade(lr_chw):
    """lr_chw: CxHxW float tensor in [0,1] -> degraded tensor, same shape."""
    arr = (lr_chw.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    arr = np.random.choice(DEGRADATIONS)(arr)
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)


# --------------------------------------------------------------------------- #
# Dataset + augmenting collate
# --------------------------------------------------------------------------- #
class HDF5PairedDataset(Dataset):
    def __init__(self, path):
        self.path = path
        with h5py.File(path, "r") as f:
            self.length = f["X"].shape[0]
            self.needs_norm = f["X"][0].dtype == np.uint8

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.path, "r") as f:
            lr, hr = f["X"][idx], f["Y"][idx]
        if self.needs_norm:
            lr, hr = lr.astype(np.float32) / 255.0, hr.astype(np.float32) / 255.0
        to_chw = lambda a: torch.from_numpy(a).permute(2, 0, 1).contiguous()
        return to_chw(lr), to_chw(hr)


def _augment(lr, hr):
    return [
        (lr, hr),
        (TF.hflip(lr), TF.hflip(hr)),
        (torch.rot90(lr, 1, [1, 2]), torch.rot90(hr, 1, [1, 2])),
        (torch.rot90(lr, 3, [1, 2]), torch.rot90(hr, 3, [1, 2])),
    ]


def collate_augment(batch):
    lrs, hrs = [], []
    for lr, hr in batch:
        for a_lr, a_hr in _augment(lr, hr):
            lrs.append(random_degrade(a_lr))   # degrade LR only
            hrs.append(a_hr)
    return torch.stack(lrs), torch.stack(hrs)


# --------------------------------------------------------------------------- #
# Checkpoint helpers
# --------------------------------------------------------------------------- #
def latest_checkpoint(d):
    best, path = -1, None
    for f in os.listdir(d):
        if f.startswith("checkpoint_") and f.endswith(".pth"):
            try:
                e = int(f.split("_")[1].split(".")[0])
            except ValueError:
                continue
            if e > best:
                best, path = e, os.path.join(d, f)
    return (best, path) if path else (0, None)


def save_ckpt(path, epoch, model, opt, scaler, sched):
    raw = getattr(model, "_orig_mod", model)
    torch.save({"epoch": epoch, "model_state": raw.state_dict(),
                "opt_state": opt.state_dict(), "scaler_state": scaler.state_dict(),
                "sched_state": sched.state_dict() if sched else None}, path)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out-dir", default="runs/edsr")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--percept", type=float, default=0.1, help="0 for a pure-L1 phase")
    ap.add_argument("--resume-lr", type=float, default=5e-5, help="LR used when resuming")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                        handlers=[logging.FileHandler(os.path.join(args.out_dir, "training.log"))])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scaler = torch.amp.GradScaler("cuda")

    ds = HDF5PairedDataset(args.h5)
    val_n = int(0.05 * len(ds))
    train_ds, val_ds = random_split(ds, [len(ds) - val_n, val_n],
                                    generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                              persistent_workers=True, pin_memory=True, collate_fn=collate_augment)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4,
                            persistent_workers=True, pin_memory=True)  # no degradation on val

    model = EDSR(num_features=64, num_blocks=16, scale=2).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=3)
    cosine = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - 3, eta_min=1e-6)
    sched = optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[3])

    l1 = nn.L1Loss()
    perceptual = PerceptualLoss().to(device)
    ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr_m = PeakSignalNoiseRatio(data_range=1.0).to(device)

    start_epoch, ckpt_path = latest_checkpoint(args.out_dir)
    if ckpt_path:
        print(f"resuming from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        # fresh optimizer at a lower LR for the fine-tune phase
        opt = optim.AdamW(model.parameters(), lr=args.resume_lr, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - start_epoch, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda")
    model = torch.compile(model)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        tr = {k: [] for k in ("l1", "ssim", "psnr", "perc")}
        for lr_img, hr_img in tqdm(train_loader, desc=f"epoch {epoch+1}"):
            lr_img, hr_img = lr_img.to(device, non_blocking=True), hr_img.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                pred = model(lr_img)
                l1_loss = l1(pred, hr_img)
                perc = perceptual(pred, hr_img) if args.percept else torch.zeros((), device=device)
                loss = l1_loss + args.percept * perc
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                pf, hf = pred.detach().float(), hr_img.float()
                tr["l1"].append(l1_loss.item()); tr["perc"].append(float(perc))
                tr["ssim"].append(ssim_m(pf, hf).item()); tr["psnr"].append(psnr_m(pf, hf).item())

        # validation on clean inputs
        model.eval()
        va = {k: [] for k in ("l1", "ssim", "psnr")}
        with torch.no_grad():
            for lr_img, hr_img in val_loader:
                lr_img, hr_img = lr_img.to(device), hr_img.to(device)
                with torch.amp.autocast("cuda"):
                    pred = model(lr_img)
                pf, hf = pred.float(), hr_img.float()
                va["l1"].append(l1(pf, hf).item())
                va["ssim"].append(ssim_m(pf, hf).item()); va["psnr"].append(psnr_m(pf, hf).item())

        sched.step()
        msg = (f"Train - L1: {np.mean(tr['l1']):.6f}, SSIM: {np.mean(tr['ssim']):.4f}, "
               f"PSNR: {np.mean(tr['psnr']):.2f}, Percept:{np.mean(tr['perc']):.2f}\n"
               f"Val   - L1: {np.mean(va['l1']):.6f}, SSIM: {np.mean(va['ssim']):.4f}, "
               f"PSNR: {np.mean(va['psnr']):.2f}")
        print(msg); logging.info(msg)
        save_ckpt(os.path.join(args.out_dir, f"checkpoint_{epoch + 1}.pth"),
                  epoch + 1, model, opt, scaler, sched)


if __name__ == "__main__":
    main()
