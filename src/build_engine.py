"""Build a TensorRT fp16 engine from an exported ONNX graph.

Uses the TensorRT Python API directly (no trtexec needed). The engine is
hardware-specific — build it on the machine you will run inference on, and do
not commit the .engine (ship the portable .onnx instead).

Usage:
    python src/build_engine.py --onnx checkpoints/edsr_x2.onnx \
        --engine checkpoints/edsr_x2_fp16.engine
"""

import argparse

import tensorrt as trt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--workspace-gb", type=int, default=4)
    args = ap.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)

    with open(args.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("ONNX parse error:", parser.get_error(i))
            raise SystemExit(1)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb << 30)
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 enabled")
    else:
        print("this GPU has no fast fp16 — building fp32")

    print("building engine (TensorRT autotunes kernels for this GPU, ~1-2 min)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("engine build returned None")
    with open(args.engine, "wb") as f:
        f.write(serialized)
    print(f"engine saved -> {args.engine}")


if __name__ == "__main__":
    main()
