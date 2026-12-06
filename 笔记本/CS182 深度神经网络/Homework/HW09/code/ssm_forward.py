"""HW09 Q1 — Coding SSM Forward.

    h_{t+1} = W h_t + U x_t + b,   h_0 = 0

Given x of shape (N, T, D), return all hidden states h_1..h_T as (N, T, H).

Parts:
  (a) recurrent unrolling                      -> ssm_recurrent
  (b) convolution with a dense kernel          -> ssm_conv
  (c) CPU timing comparison
  (d) same code on GPU (CUDA / MPS)
  (e) GPU timing comparison
  (f) diagonal W: elementwise recurrence vs depthwise convolution

Usage:  python3 ssm_forward.py            # runs CPU, then GPU if available
"""

import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).parent / "outputs"


# --------------------------------------------------------------------------
# (a) Recurrent forward
# --------------------------------------------------------------------------
def ssm_recurrent(x, W, U, b):
    """x: (N, T, D), W: (H, H), U: (H, D), b: (H,)  ->  (N, T, H)."""
    N, T, _ = x.shape
    h = x.new_zeros(N, W.shape[0])
    hs = []
    for t in range(T):
        h = h @ W.T + x[:, t, :] @ U.T + b
        hs.append(h)
    return torch.stack(hs, dim=1)


# --------------------------------------------------------------------------
# (b) Convolutional forward
# --------------------------------------------------------------------------
def matrix_powers(W, T):
    """[I, W, W^2, ..., W^{T-1}] as (T, H, H) by divide-and-conquer doubling.

    Given the block [I, ..., W^{m-1}] and W^m, the next block is
    W^m @ [I, ..., W^{m-1}] = [W^m, ..., W^{2m-1}], then square W^m.
    Only log2(T) sequential steps instead of T. Requires T a power of two.
    """
    assert T >= 1 and (T & (T - 1)) == 0, "T must be a positive power of two"
    powers = torch.eye(W.shape[0], dtype=W.dtype, device=W.device).unsqueeze(0)
    Wm = W  # W^m, with m = current number of powers
    while powers.shape[0] < T:
        powers = torch.cat([powers, Wm @ powers], dim=0)
        Wm = Wm @ Wm
    return powers


def build_kernel(W, T):
    """Conv1d weight K of shape (H_out, H_in, T) with K[:, :, j] = W^{T-1-j}.

    Unrolling gives h_{t+1} = sum_{j<=t} W^{t-j} s_j. conv1d is a
    cross-correlation, so the kernel is the time-reversed list of powers.
    """
    powers = matrix_powers(W, T)  # (T, H, H)
    return powers.flip(0).permute(1, 2, 0).contiguous()


def ssm_conv(x, W, U, b):
    """Same output as ssm_recurrent, computed with one causal conv1d."""
    T = x.shape[1]
    s = x @ U.T + b  # (N, T, H), bias included at every step
    s = F.pad(s.transpose(1, 2), (T - 1, 0))  # (N, H, 2T-1), causal padding
    K = build_kernel(W, T)
    return F.conv1d(s, K).transpose(1, 2)  # (N, T, H)


# --------------------------------------------------------------------------
# (f) Diagonal W: W = diag(r)
# --------------------------------------------------------------------------
def ssm_recurrent_diag(x, r, U, b):
    """r: (H,) diagonal of W. Elementwise multiply replaces the matmul."""
    N, T, _ = x.shape
    h = x.new_zeros(N, r.shape[0])
    hs = []
    for t in range(T):
        h = h * r + x[:, t, :] @ U.T + b
        hs.append(h)
    return torch.stack(hs, dim=1)


def build_kernel_diag(r, T):
    """Depthwise kernel (H, 1, T) with K[i, 0, j] = r_i^{T-1-j}."""
    exps = torch.arange(T - 1, -1, -1, device=r.device, dtype=r.dtype)
    return (r.unsqueeze(1) ** exps.unsqueeze(0)).unsqueeze(1)


def ssm_conv_diag(x, r, U, b):
    T, H = x.shape[1], r.shape[0]
    s = x @ U.T + b
    s = F.pad(s.transpose(1, 2), (T - 1, 0))
    K = build_kernel_diag(r, T)
    return F.conv1d(s, K, groups=H).transpose(1, 2)


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def make_problem(N, T, D, H, device, dtype, diag=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, T, D, generator=g, dtype=dtype)
    U = torch.randn(H, D, generator=g, dtype=dtype) / D**0.5
    b = torch.randn(H, generator=g, dtype=dtype) * 0.1
    if diag:
        W = torch.rand(H, generator=g, dtype=dtype) * 1.8 - 0.9  # r in (-0.9, 0.9)
    else:
        W = torch.randn(H, H, generator=g, dtype=dtype)
        W = 0.9 * W / torch.linalg.matrix_norm(W, ord=2)  # spectral norm 0.9: stable
    return tuple(a.to(device) for a in (x, W, U, b))


@torch.no_grad()
def time_fn(fn, args, device, warmup=2, repeats=7):
    """Median wall time in ms, after warmup, synchronizing the device.
    Kernel construction is inside fn, so it is included in the timing."""
    for _ in range(warmup):
        fn(*args)
    sync(device)
    ts = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn(*args)
        sync(device)
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


@torch.no_grad()
def check_correctness(device, dtype):
    """Max abs difference between the recurrent and conv implementations."""
    out = {}
    args = make_problem(4, 64, 5, 8, device, dtype)
    ref = ssm_recurrent(*args)
    out["dense"] = (ref - ssm_conv(*args)).abs().max().item()
    out["shape"] = list(ref.shape)
    args = make_problem(4, 64, 5, 8, device, dtype, diag=True)
    ref_d = ssm_recurrent_diag(*args)
    out["diag_conv"] = (ref_d - ssm_conv_diag(*args)).abs().max().item()
    # diagonal recurrence must equal the dense recurrence with W = diag(r)
    x, r, U, b = args
    out["diag_vs_dense"] = (ref_d - ssm_recurrent(x, torch.diag(r), U, b)).abs().max().item()
    return out


def run_grid(device, dtype, diag, N, D, Hs, Ts):
    rec, conv = (ssm_recurrent_diag, ssm_conv_diag) if diag else (ssm_recurrent, ssm_conv)
    rows = []
    for H in Hs:
        for T in Ts:
            args = make_problem(N, T, D, H, device, dtype, diag=diag)
            tr = time_fn(rec, args, device)
            tc = time_fn(conv, args, device)
            rows.append({"H": H, "T": T, "recurrent_ms": tr, "conv_ms": tc, "rec_over_conv": tr / tc})
            print(f"  H={H:4d} T={T:4d} | recurrent {tr:9.3f} ms | conv {tc:9.3f} ms | rec/conv = {tr / tc:6.2f}x")
    return rows


def plot(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(dev, kind) for dev in results for kind in ("dense", "diag") if kind in results[dev]]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
    for ax, (dev, kind) in zip(axes[0], panels):
        rows = results[dev][kind]
        for i, H in enumerate(sorted({r["H"] for r in rows})):
            sub = [r for r in rows if r["H"] == H]
            Ts = [r["T"] for r in sub]
            ax.plot(Ts, [r["recurrent_ms"] for r in sub], "o-", color=f"C{i}", label=f"recurrent H={H}")
            ax.plot(Ts, [r["conv_ms"] for r in sub], "s--", color=f"C{i}", label=f"conv H={H}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length T")
        ax.set_ylabel("median time (ms)")
        ax.set_title(f"{dev} — {'diagonal W (depthwise)' if kind == 'diag' else 'dense W'}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    N, D = 32, 16
    Ts = [16, 32, 64, 128, 256]
    results = {}
    info = {"torch": torch.__version__, "cpu_threads": torch.get_num_threads(), "N": N, "D": D}

    # ---- CPU: parts (a)-(c) ----
    cpu = torch.device("cpu")
    print("== Correctness on CPU (float64) ==")
    info["cpu_check_float64"] = check_correctness(cpu, torch.float64)
    print(" ", info["cpu_check_float64"])
    results["cpu"] = {}
    print(f"== (c) CPU timing, dense W  (N={N}, D={D}, float32) ==")
    results["cpu"]["dense"] = run_grid(cpu, torch.float32, False, N, D, [16, 64], Ts)
    print("== CPU timing, diagonal W ==")
    results["cpu"]["diag"] = run_grid(cpu, torch.float32, True, N, D, [64, 256], Ts)

    # ---- GPU: parts (d)-(f) ----
    if torch.cuda.is_available():
        gpu = torch.device("cuda")
    elif torch.backends.mps.is_available():
        gpu = torch.device("mps")
    else:
        gpu = None
    if gpu is None:
        print("No CUDA/MPS device: no GPU timing was measured.")
        info["gpu"] = None
    else:
        name = gpu.type
        info["gpu"] = name
        print(f"== (d) Correctness on {name} (float32) ==")
        info["gpu_check_float32"] = check_correctness(gpu, torch.float32)
        print(" ", info["gpu_check_float32"])
        results[name] = {}
        print(f"== (e) {name} timing, dense W ==")
        results[name]["dense"] = run_grid(gpu, torch.float32, False, N, D, [16, 64], Ts)
        print(f"== (f) {name} timing, diagonal W: elementwise recurrence vs depthwise conv ==")
        results[name]["diag"] = run_grid(gpu, torch.float32, True, N, D, [64, 256], Ts)

    (OUT / "ssm_timing.json").write_text(json.dumps({"info": info, "results": results}, indent=2))
    plot(results, OUT / "ssm_timing.png")
    print("saved:", OUT / "ssm_timing.json", OUT / "ssm_timing.png")


if __name__ == "__main__":
    main()
