"""Parse the phase-2 training log and render training-curve figures.

Produces assets/training_curves.png from logs/training_phase2.log. The vertical
marker shows where the VGG perceptual loss was switched on (epoch 51): note how
PSNR/SSIM tick *down* slightly at that point — the model trades a little pixel
fidelity for perceptual sharpness. The train/val gap is expected: heavy random
degradation (JPEG/noise/blur/downscale) is applied to the *train* inputs only.
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "training_phase2.log"
OUT = ROOT / "assets" / "training_curves.png"

TRAIN_RE = re.compile(r"Train - L1: ([\d.]+), SSIM: ([\d.]+), PSNR: ([\d.]+)")
VAL_RE = re.compile(r"Val\s+- L1: ([\d.]+), SSIM: ([\d.]+), PSNR: ([\d.]+)")
PERCEPT_RE = re.compile(r"Percept:")


def parse(path):
    epochs = []
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        m = TRAIN_RE.search(line)
        if not m:
            continue
        # the val line follows immediately
        vm = VAL_RE.search(lines[i + 1]) if i + 1 < len(lines) else None
        if not vm:
            continue
        epochs.append({
            "train_l1": float(m.group(1)), "train_ssim": float(m.group(2)), "train_psnr": float(m.group(3)),
            "val_l1": float(vm.group(1)), "val_ssim": float(vm.group(2)), "val_psnr": float(vm.group(3)),
            "perceptual": bool(PERCEPT_RE.search(line)),
        })
    return epochs


def main():
    ep = parse(LOG)
    x = list(range(1, len(ep) + 1))
    switch = next((i + 1 for i, e in enumerate(ep) if e["perceptual"]), None)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle("EDSR ×2 — phase-2 training (53 epochs, RTX 5070)", fontsize=14, fontweight="bold")

    def draw(ax, key, title, ylabel):
        ax.plot(x, [e[f"train_{key}"] for e in ep], label="train", color="#4C72B0", lw=1.8)
        ax.plot(x, [e[f"val_{key}"] for e in ep], label="val", color="#DD8452", lw=1.8)
        if switch:
            ax.axvline(switch, color="#C44E52", ls="--", lw=1.2, alpha=0.8)
            ax.text(switch + 0.4, ax.get_ylim()[0], " +perceptual", color="#C44E52",
                    fontsize=8, va="bottom", rotation=90)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", fontsize=9)

    draw(ax1, "psnr", "PSNR (higher = better)", "dB")
    draw(ax2, "ssim", "SSIM (higher = better)", "SSIM")
    draw(ax3, "l1", "L1 loss (lower = better)", "L1")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=130)
    print(f"saved {OUT}  ({len(ep)} epochs, perceptual switch at epoch {switch})")


if __name__ == "__main__":
    main()
