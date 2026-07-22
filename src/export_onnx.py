"""Export a trained EDSR ×2 checkpoint to ONNX (static 1080p input shape).

Static shape is intentional: the target use case is a fixed 1080p -> 4K pass,
which TensorRT optimises far more aggressively than a dynamic graph. The graph
is exported in fp32; fp16 is enabled later at engine-build time (build_engine.py)
to avoid double quantisation.

Usage:
    python src/export_onnx.py --ckpt checkpoints/edsr_x2_perceptual.pth \
        --onnx checkpoints/edsr_x2.onnx --height 1080 --width 1920
"""

import argparse

import torch

from model import EDSR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--width", type=int, default=1920)
    args = ap.parse_args()

    # Tracing at full 1080p allocates several GB of activations; do it on the
    # GPU when available so we don't OOM host RAM.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EDSR(num_channels=3, num_features=64, num_blocks=16, scale=2).eval()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.float().to(device)

    x = torch.randn(1, 3, args.height, args.width, device=device)
    print(f"exporting {args.ckpt} -> {args.onnx}  (static {tuple(x.shape)})")
    torch.onnx.export(
        model, (x,), args.onnx,
        input_names=["input"], output_names=["output"],
        opset_version=17,   # opset 17 maps PixelShuffle -> DepthToSpace cleanly
        dynamo=False,
    )
    print("done. build an engine with:  python src/build_engine.py --onnx", args.onnx)


if __name__ == "__main__":
    main()
