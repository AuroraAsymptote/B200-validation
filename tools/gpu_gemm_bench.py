#!/usr/bin/env python3
"""Optional dense GEMM benchmark helper (BF16 / FP8 / FP4 / TF32 / FP64) for GB300 GPU acceptance.

Includes a 2-second GPU thermal/DVFS boost pre-heat phase followed by N rounds (default 3)
of large-matrix (16384^3 default) GEMM timing with numerical correctness verification.
Exits 77 if PyTorch or the requested precision is unavailable so the suite skips cleanly.
"""
import argparse
import json
import math
import multiprocessing as mp
import statistics
import sys
import time


def _burn_worker(gpu_idx: int, duration_s: float, mnk: int, q):
    import torch
    torch.cuda.set_device(gpu_idx)
    dev = torch.device(f"cuda:{gpu_idx}")
    n_gpus = torch.cuda.device_count()
    peer_dev = torch.device(f"cuda:{(gpu_idx + 1) % n_gpus}") if n_gpus > 1 else None
    use_fp8 = hasattr(torch, "float8_e4m3fn") and hasattr(torch, "_scaled_mm")
    a_bf = torch.randn((mnk, mnk), device=dev, dtype=torch.bfloat16)
    b_bf = torch.randn((mnk, mnk), device=dev, dtype=torch.bfloat16)
    if use_fp8:
        a_f8 = a_bf.to(torch.float8_e4m3fn)
        b_f8 = b_bf.to(torch.float8_e4m3fn).t()
        sa = torch.tensor(1.0, device=dev, dtype=torch.float32)
        sb = torch.tensor(1.0, device=dev, dtype=torch.float32)
    hbm_buf = torch.randn((256 * 1024 * 1024,), device=dev, dtype=torch.bfloat16)  # 512 MiB stream buffer
    p2p_src = torch.randn((32 * 1024 * 1024,), device=dev, dtype=torch.bfloat16) if peer_dev else None
    iters = 0
    t_end = time.monotonic() + duration_s
    while time.monotonic() < t_end:
        for _ in range(8):
            if use_fp8:
                out = torch._scaled_mm(a_f8, b_f8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
                if isinstance(out, tuple):
                    out = out[0]
            else:
                out = torch.matmul(a_bf, b_bf)
            out2 = torch.matmul(a_bf, b_bf)
            hbm_buf.add_(0.0001)
            if peer_dev is not None:
                _ = p2p_src.to(peer_dev, non_blocking=True)
            iters += 1
        torch.cuda.synchronize(dev)
        if not (torch.isfinite(out[0, 0]).item() and torch.isfinite(out2[0, 0]).item()):
            q.put((gpu_idx, False, iters, "Non-finite tensor detected during burn-in"))
            return
    q.put((gpu_idx, True, iters, "OK"))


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

    if args.burn_seconds > 0:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        n_gpus = torch.cuda.device_count()
        procs = [ctx.Process(target=_burn_worker, args=(g, args.burn_seconds, args.m, q))
                 for g in range(n_gpus)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        results = [q.get() for _ in range(len(procs)) if not q.empty()]
        ok = len(results) == n_gpus and all(r[1] for r in results)
        print(json.dumps({
            "mode": "burn",
            "gpus": n_gpus,
            "seconds": args.burn_seconds,
            "verified": ok,
            "results": results,
        }, ensure_ascii=False))
        return 0 if ok else 1

    device = torch.device("cuda:0")
    m, n, k = args.m, args.n, args.k
    if args.dtype == "fp64" and m > 8192:
        m = n = k = 8192
    flops = 2.0 * m * n * k

    def make_runner():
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

        if args.dtype in ("bf16", "fp16", "tf32", "fp32", "fp64"):
            dt = {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "tf32": torch.float32,
                "fp32": torch.float32,
                "fp64": torch.float64,
            }[args.dtype]
            ra = torch.eye(256, device=device, dtype=dt)
            rb = (torch.arange(256 * 256, device=device, dtype=torch.float32).reshape(256, 256) / 65536.0)
            rc = torch.matmul(ra, rb.to(dt)).float()
            if (rc - rb).abs().max().item() >= 0.05:
                print("Deterministic GEMM identity verification failed", file=sys.stderr)
                return 1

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
                fn()
            end.record()
            torch.cuda.synchronize(device)
            ms = start.elapsed_time(end) / args.iters
            tflops = (flops / (ms * 1e-3)) / 1e12
            if not math.isfinite(tflops) or tflops <= 0:
                print("Invalid TFLOP/s measurement", file=sys.stderr)
                return 1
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
        "gpu": torch.cuda.get_device_name(0),
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
