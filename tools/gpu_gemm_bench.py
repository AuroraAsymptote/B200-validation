#!/usr/bin/env python3
"""Dense GEMM and 72-rank simultaneous load helper for GB300 GPU acceptance.

Includes a 2-second GPU thermal/DVFS boost pre-heat phase followed by N rounds (default 3)
of large-matrix (16384^3 default) GEMM timing with numerical correctness verification.
Exits 77 if PyTorch or the requested precision is unavailable so the suite skips cleanly.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time


def rack_burn(torch, duration, n):
    """One torchrun process per GPU. All ranks leave on the same collective."""
    import torch.distributed as dist
    gpu = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(gpu)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 72 or torch.cuda.device_count() != 4:
        raise RuntimeError("Expected 18 trays with four GPUs each")
    exercise(torch, dist, gpu, duration, n)
    dist.destroy_process_group()


def exercise(torch, dist, gpu, duration, n):
    rank, world = dist.get_rank(), dist.get_world_size()
    uid = str(torch.cuda.get_device_properties(gpu).uuid).removeprefix("GPU-")
    os.write(1, f"RACK_GPU {rank} GPU-{uid}\n".encode())
    if duration == 0:
        probe = torch.tensor([rank + 1], device="cuda")
        dist.all_reduce(probe)
        if probe.item() != world * (world + 1) // 2:
            raise RuntimeError("72-rank AllReduce mismatch")
        dist.barrier()
        if gpu == 0:
            print("PROBE_OK", flush=True)
        return
    a = torch.randn((n, n), dtype=torch.bfloat16, device="cuda")
    b = torch.randn_like(a)
    x, y = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn).T
    scale = torch.ones(1, device="cuda")
    # 64 MiB per collective. Integer sums are exact in FP32.
    pattern = torch.arange(2**24, dtype=torch.float32, device="cuda").remainder_(127)
    expected = pattern * world + world * (world + 1) // 2
    data = torch.empty_like(pattern)
    # Small independent references from actual inputs, including FP8 quantization.
    def reference(left, right):
        lhs = left[::1024].float().cpu().double()
        rhs = right[:, ::1024].float().cpu().double()
        return (lhs @ rhs).float().cuda()

    refs = (reference(x, y), reference(a, b))
    dist.barrier()
    torch.cuda.synchronize()
    start = time.monotonic()
    rounds = 0
    while True:
        for _ in range(16):
            out = torch._scaled_mm(x, y, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)
            bf = torch.mm(a, b)
        if isinstance(out, tuple):
            out = out[0]
        rounds += 1
        torch.add(pattern, rank + 1 + (rounds % 2), out=data)
        data[0] = int(time.monotonic() - start >= duration)
        dist.all_reduce(data)
        valid = (data[1:] == expected[1:] + (rounds % 2) * world).all()
        valid &= torch.isfinite(out[::64, ::64]).all() & torch.isfinite(bf[::64, ::64]).all()
        done = data[0].item() == world
        if rounds == 1 or rounds % 256 == 0 or done:
            for result, ref in zip((out, bf), refs):
                delta = (result[::1024, ::1024].float() - ref).abs()
                valid &= (delta <= 0.012 * (math.sqrt(n) + ref.abs())).all()
        if not valid.item():
            raise RuntimeError(f"rank {rank} GEMM/AllReduce validation failed at step {rounds}")
        if done:
            break
    elapsed = time.monotonic() - start
    dist.barrier()
    if gpu == 0:
        print(f"RACK_BURN node={rank // 4} ranks={world} rounds={rounds} seconds={elapsed:.3f} wrong=0", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Dense GPU GEMM acceptance microbenchmark & burn-in helper")
    parser.add_argument("--dtype", choices=("bf16", "fp8", "fp4", "tf32", "fp16", "fp32", "fp64"),
                        default="bf16")
    parser.add_argument("--m", type=int, default=16384)
    parser.add_argument("--n", type=int, default=16384)
    parser.add_argument("--k", type=int, default=16384)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--preheat-seconds", type=float, default=1.5)
    parser.add_argument("--check-ranks", action="store_true")
    parser.add_argument("--burn-seconds", type=float, default=0.0,
                        help="Run continuous multi-GPU FP8+BF16+HBM+NVLink thermal/power burn-in")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        print("torch not installed", file=sys.stderr)
        return 77

    if not torch.cuda.is_available():
        print("CUDA device not available", file=sys.stderr)
        return 77

    if args.check_ranks or args.burn_seconds > 0:
        rack_burn(torch, args.burn_seconds, args.m)
        return 0

    device = torch.device("cuda:0")
    m, n, k = args.m, args.n, args.k
    if args.dtype == "fp64" and m > 8192:
        m = n = k = 8192
    flops = 2.0 * m * n * k

    a = b = None

    def make_runner():
        nonlocal a, b
        if args.dtype == "bf16":
            a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
            b = torch.randn((k, n), device=device, dtype=torch.bfloat16)
            return lambda: torch.matmul(a, b)
        if args.dtype == "fp16":
            a = torch.randn((m, k), device=device, dtype=torch.float16)
            b = torch.randn((k, n), device=device, dtype=torch.float16)
            return lambda: torch.matmul(a, b)
        if args.dtype in ("tf32", "fp32"):
            torch.backends.cuda.matmul.allow_tf32 = True
            a = torch.randn((m, k), device=device, dtype=torch.float32)
            b = torch.randn((k, n), device=device, dtype=torch.float32)
            return lambda: torch.matmul(a, b)
        if args.dtype == "fp64":
            a = torch.randn((m, k), device=device, dtype=torch.float64)
            b = torch.randn((k, n), device=device, dtype=torch.float64)
            return lambda: torch.matmul(a, b)
        if args.dtype == "fp8":
            if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
                print("FP8 _scaled_mm unsupported in this PyTorch build", file=sys.stderr)
                sys.exit(77)
            a = torch.randn((m, k), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            b = torch.randn((n, k), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
            sa = torch.tensor(1.0, device=device, dtype=torch.float32)
            sb = torch.tensor(1.0, device=device, dtype=torch.float32)
            return lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        if args.dtype == "fp4":
            print("FP4 peak measurement requires cutlass_profiler SM103 block_scaled_gemm", file=sys.stderr)
            sys.exit(77)
        sys.exit(77)

    try:
        fn = make_runner()
        out = fn()
        if isinstance(out, tuple):
            out = out[0]
        torch.cuda.synchronize(device)
        if not torch.isfinite(out).all().item():
            print("Non-finite GEMM output detected", file=sys.stderr)
            return 1

        # Keep the operands of the timed problem. Check dispersed entries on
        # the CPU using full K dot products, including the quantized FP8 data.
        def check_sample(candidate):
            if isinstance(candidate, tuple):
                candidate = candidate[0]
            rows = torch.linspace(0, m - 1, min(m, 24), device=device).long()
            cols = torch.linspace(0, n - 1, min(n, 24), device=device).long()
            left = a.contiguous().view(torch.uint8).index_select(0, rows).view(a.dtype).float().cpu().double()
            right = b.T.contiguous().view(torch.uint8).index_select(0, cols).view(b.dtype).float().cpu().double()
            reference = left @ right.T
            actual = candidate[rows[:, None], cols].cpu().double()
            if args.dtype == "fp64":
                reference = a[rows].cpu() @ b.T[cols].cpu().T
            tol = {"fp64": 1e-10, "fp8": 0.012, "bf16": 0.012,
                   "fp16": 0.004}.get(args.dtype, 0.003)
            error = (actual - reference).abs()
            if not torch.isfinite(error).all() or error.max() > tol * (math.sqrt(k) + reference.abs().max()):
                raise RuntimeError(f"sample mismatch max_abs_error={error.max().item()}")
            return error.max().item()

        errors = [check_sample(out)]
        # Pre-heat GPU clocks & board power into steady boost regime before round 1
        t_end = time.monotonic() + max(0.0, args.preheat_seconds)
        while time.monotonic() < t_end:
            fn()
        torch.cuda.synchronize(device)

        round_tflops = []
        for _ in range(args.rounds):
            for _ in range(args.warmup):
                fn()
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                measured = fn()
            end.record()
            torch.cuda.synchronize(device)
            ms = start.elapsed_time(end) / args.iters
            tflops = (flops / (ms * 1e-3)) / 1e12
            if not math.isfinite(tflops) or tflops <= 0:
                print("Invalid TFLOP/s measurement", file=sys.stderr)
                return 1
            errors.append(check_sample(measured))
            round_tflops.append(round(tflops, 2))
    except RuntimeError as exc:
        print(f"Runtime unsupported or failed: {exc}", file=sys.stderr)
        return 77 if "not implemented" in str(exc).lower() or "unsupported" in str(exc).lower() else 1

    payload = {
        "dtype": args.dtype,
        "shape": [m, n, k],
        "rounds": args.rounds,
        "round_tflops": round_tflops,
        "median_tflops": round(statistics.median(round_tflops), 2),
        "max_tflops": round(max(round_tflops), 2),
        "verified": True,
        "sample_max_abs_errors": errors,
        "gpu": torch.cuda.get_device_name(0),
        "uuid": "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-"),
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
