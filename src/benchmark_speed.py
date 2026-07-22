"""Speed ladder for EDSR ×2 at a fixed 1080p -> 4K workload.

Measures inference latency (median over N runs) for progressively more
optimised backends on the *same* weights and input:

    1. torch fp16 (eager)         — naive baseline
    2. + channels_last            — better memory layout for conv
    3. + torch.compile            — kernel fusion / autotuning
    4. + TensorRT fp16 engine     — hardware-tuned kernels (the maximum)

EDSR at this resolution is memory-bound, so the win comes from fusion and
layout, not raw FLOPs. All numbers are measured live on the current GPU — nothing
is hard-coded, so the ladder reflects *your* card.

Usage:
    python src/benchmark_speed.py --ckpt checkpoints/edsr_x2_perceptual.pth \
        --onnx checkpoints/edsr_x2.onnx            # onnx optional; TRT skipped if absent
"""

import argparse
import gc
import statistics
import threading
import time

import torch

from model import EDSR

DEVICE = "cuda"

# Free device memory at import time, before we allocate anything. Peak usage is
# reported relative to this so it reflects *our* footprint, not the whole card.
_BASE_FREE = None


def load_model(ckpt_path):
    model = EDSR(num_channels=3, num_features=64, num_blocks=16, scale=2).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model


@torch.no_grad()
def timeit(fn, x, n_iters=30, warmup=8):
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()

    # Poll real device memory from a side thread while the timed loop runs.
    # torch.cuda.max_memory_allocated() only counts the PyTorch caching
    # allocator, so it misses TensorRT and torch.compile/cudagraph pools that
    # allocate outside it — mem_get_info() sees the true footprint.
    stop = threading.Event()
    min_free = [torch.cuda.mem_get_info()[0]]

    def poll():
        while not stop.is_set():
            free = torch.cuda.mem_get_info()[0]
            if free < min_free[0]:
                min_free[0] = free
            time.sleep(0.001)

    watcher = threading.Thread(target=poll, daemon=True)
    watcher.start()

    times = []
    for _ in range(n_iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(x)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))

    stop.set()
    watcher.join()
    med = statistics.median(times)
    peak_gb = (_BASE_FREE - min_free[0]) / 1024 ** 3   # our footprint over baseline
    return med, 1000.0 / med, peak_gb


def build_trt_runner(onnx_path):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("failed to parse ONNX")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    print("  building TensorRT fp16 engine (autotuning kernels, ~1-2 min)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("engine build returned None")

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    ctx = engine.create_execution_context()
    in_name = next(engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT)
    out_name = next(engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
                    if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT)

    def run(x):
        x = x.float().contiguous()
        ctx.set_input_shape(in_name, tuple(x.shape))
        out = torch.empty(tuple(ctx.get_tensor_shape(out_name)), dtype=torch.float32, device="cuda")
        ctx.set_tensor_address(in_name, x.data_ptr())
        ctx.set_tensor_address(out_name, out.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return out
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", default=None, help="ONNX for the TensorRT stage (optional)")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    global _BASE_FREE
    torch.cuda.init()
    _BASE_FREE = torch.cuda.mem_get_info()[0]   # free memory before we allocate anything
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    print(f"workload: {args.width}x{args.height} -> {args.width*2}x{args.height*2}")
    print(f"baseline free VRAM: {_BASE_FREE/1024**3:.2f} GB (peak column = usage over this)\n")

    x16 = torch.randn(1, 3, args.height, args.width, device=DEVICE, dtype=torch.float16)
    rows = []

    def free():
        """Release cached allocations so each stage's peak reflects its own footprint."""
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # 1. eager fp16
    m = load_model(args.ckpt).to(DEVICE, torch.float16)
    rows.append(("torch fp16 (eager)", *timeit(m, x16, args.iters)))
    del m
    free()

    # 2. channels_last
    m_cl = load_model(args.ckpt).to(DEVICE, torch.float16).to(memory_format=torch.channels_last)
    x_cl = x16.to(memory_format=torch.channels_last)
    rows.append(("+ channels_last", *timeit(m_cl, x_cl, args.iters)))
    del m_cl, x_cl
    free()

    # 3. torch.compile
    m_c = torch.compile(load_model(args.ckpt).to(DEVICE, torch.float16), mode="max-autotune")
    rows.append(("+ torch.compile", *timeit(m_c, x16, args.iters)))
    del m_c
    free()

    # 4. TensorRT fp16
    if args.onnx:
        try:
            run = build_trt_runner(args.onnx)
            x32 = x16.float()
            rows.append(("+ TensorRT fp16", *timeit(run, x32, args.iters)))
        except Exception as ex:  # noqa: BLE001
            print("  TensorRT stage skipped:", repr(ex))

    print("\n========== SPEED LADDER (1080p -> 4K) ==========")
    print(f"{'backend':<22}{'latency':>12}{'fps':>8}{'peak VRAM':>12}")
    for name, med, fps, peak in rows:
        print(f"{name:<22}{med:>9.1f} ms{fps:>8.1f}{peak:>10.2f} GB")
    if len(rows) > 1:
        speedup = rows[0][1] / rows[-1][1]
        print(f"\nfinal speedup vs eager baseline: {speedup:.1f}x")


if __name__ == "__main__":
    main()
