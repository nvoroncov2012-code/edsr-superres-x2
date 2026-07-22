# EDSR ×2 — real-world image super-resolution

A compact **EDSR** (Enhanced Deep Super-Resolution) network that upscales images
**2×** (e.g. 1080p → 4K). It is trained not on clean bicubic downscales but on a
bank of **real-world degradations** (JPEG artifacts, noise, blur, re-compression),
so it holds up on actual photos and video frames — and it runs at **13 fps for a
full 1080p → 4K pass** on an RTX 5070 once compiled to TensorRT.

Only **1.37M parameters** (≈5.5 MB). No GAN, no diffusion — just a well-trained
residual CNN with an honest optimisation story.

<p align="center">
  <img src="assets/comparison_denim.png" width="760"><br>
  <em>1080p → 4K. Bicubic (left) vs EDSR (middle) vs ground truth (right).</em>
</p>

---

## Results

### Quality — DIV2K validation (25 images, 4K → downscaled → restored)

| Method            | PSNR ↑        | SSIM ↑     | L1 ↓        |
|-------------------|---------------|------------|-------------|
| Bicubic ×2        | 31.86 dB      | 0.9202     | 0.01558     |
| **EDSR ×2 (ours)**| **32.52 dB**  | **0.9241** | **0.01489** |
| _gain_            | _+0.66 dB_    | _+0.0038_  | _−0.0007_   |

PSNR understates the real difference — the perceptual-loss fine-tune deliberately
trades a fraction of a dB for **visibly sharper edges and texture** (see the
comparison strips in [`assets/`](assets/)). Metrics are a compass, not the map.

### Speed — the optimisation ladder (1080p → 4K, fp16, RTX 5070)

<p align="center"><img src="assets/speed_ladder.png" width="720"></p>

| Backend                | Latency  | FPS   | Peak VRAM |
|------------------------|----------|-------|-----------|
| torch fp16 (eager)     | 277.0 ms | 3.6   | 4.81 GB   |
| + channels_last        | 211.6 ms | 4.7   | 3.28 GB   |
| + torch.compile        | 154.1 ms | 6.5   | 3.30 GB   |
| **+ TensorRT fp16**    | **75.8 ms** | **13.2** | 5.94 GB   |

**3.7× faster** than the naive baseline. EDSR at this resolution is memory-bound
(the 64-channel activations at 1080p dominate), so the win comes from layout +
kernel fusion, not raw FLOPs — and VRAM stays in the 3–6 GB range across backends.
TensorRT is the fastest but not the lightest here: it reserves a large workspace
pool (tunable via `--workspace-gb` in `build_engine.py`).

Peak VRAM is the process's real device footprint, sampled from `mem_get_info()`
during the timed loop — not `max_memory_allocated()`, which only sees the PyTorch
caching allocator and misses TensorRT / cudagraph pools entirely. All numbers are
measured live by [`src/benchmark_speed.py`](src/benchmark_speed.py), so they
reflect *your* card.

---

## Training story

<p align="center"><img src="assets/training_curves.png" width="900"></p>

Two things in these curves are worth understanding:

1. **The train/val gap is intentional.** Heavy random degradation (JPEG, noise,
   blur, motion blur, downscale, repeated compression) is applied to the *training*
   LR inputs only; validation sees clean bicubic LR. So the model is forced to
   learn restoration, and val PSNR (~30 dB, clean) sits well above train PSNR
   (~26.6 dB, degraded). This is a feature of the recipe, not overfitting.

2. **The dip at epoch 51 is the perceptual switch.** The first 50 epochs use pure
   **L1** loss; the final epochs add a **VGG19 perceptual** term (`L1 + 0.1·perceptual`).
   PSNR/SSIM tick *down* slightly — that's the expected pixel-fidelity ↔ perceptual-
   sharpness trade. The shipped model is the perceptual one.

- **Data:** paired LR/HR crops in an HDF5 file, augmented with flips + 90° rotations.
- **Optimiser:** AdamW, cosine schedule with warmup, AMP (fp16), grad-clip 1.0.
- **Two-phase:** train pure-L1 to convergence, then resume (auto-loads latest
  checkpoint, drops LR to 5e-5) and turn on the perceptual term for the finish.

---

## Quickstart

```bash
pip install -r requirements.txt   # install a CUDA-matched torch from pytorch.org first
```

### Upscale an image (or a folder)

```bash
python src/infer.py \
  --ckpt checkpoints/edsr_x2_perceptual.pth \
  --input photo.jpg --output photo_x2.png --fp16
```

Use `--tile 512` for very large inputs to bound VRAM (tiles are blended, seamless).

### Reproduce the quality benchmark

```bash
python src/benchmark.py \
  --ckpt checkpoints/edsr_x2_perceptual.pth \
  --hr-dir /path/to/DIV2K_valid_HR --limit 25 --save-crops assets
```

### Reproduce the speed ladder (needs TensorRT for the last rung)

```bash
python src/benchmark_speed.py \
  --ckpt checkpoints/edsr_x2_perceptual.pth \
  --onnx checkpoints/edsr_x2.onnx
```

### Maximum speed — TensorRT engine

```bash
python src/export_onnx.py   --ckpt checkpoints/edsr_x2_perceptual.pth --onnx checkpoints/edsr_x2.onnx
python src/build_engine.py  --onnx checkpoints/edsr_x2.onnx --engine checkpoints/edsr_x2_fp16.engine
```

The `.engine` is GPU-specific — build it locally; ship only the portable `.onnx`.

### Train your own

```bash
python src/train.py --h5 data/pairs.h5 --out-dir runs/edsr --epochs 70          # phase 1: pure L1
python src/train.py --h5 data/pairs.h5 --out-dir runs/edsr --epochs 74 --percept 0.1  # resume + perceptual
```

---

## Model

Lightweight EDSR: `initial conv → 16× residual blocks (res_scale 0.1) → conv →
PixelShuffle ×2 → conv`. 64 feature channels, 1.37M params. Defined once in
[`src/model.py`](src/model.py) and shared by training, inference and export.

> Lim et al., *Enhanced Deep Residual Networks for Single Image Super-Resolution*, CVPRW 2017.

## Repository layout

```
src/model.py            EDSR architecture (single source of truth)
src/train.py            training with degradation bank + perceptual loss
src/infer.py            single-image / folder inference (tiling supported)
src/benchmark.py        quality vs bicubic on a HR image folder
src/benchmark_speed.py  live speed ladder: eager → channels_last → compile → TRT
src/export_onnx.py      checkpoint → ONNX (static 1080p shape)
src/build_engine.py     ONNX → TensorRT fp16 engine
tools/plot_training.py  training-log → curves
checkpoints/            edsr_x2_perceptual.pth (shipped), edsr_x2_l1.pth, edsr_x2.onnx
logs/                   raw training logs
assets/                 figures used in this README
```

## License

[MIT](LICENSE).
