"""Fill the TODO cells of the official HW09 SSM notebooks, execute them, and
write *_solved.ipynb with real outputs (stdout + figures) embedded.

Usage:  python3 solve_and_run.py
The starter notebooks are left untouched.
"""

import base64
import contextlib
import io
import json
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "outputs"

# --------------------------------------------------------------------------
# Solutions, keyed by the function each TODO cell defines
# --------------------------------------------------------------------------
SOLUTIONS = {
    "unrolled_ssm_forward": '''def unrolled_ssm_forward(W, U, b, x):
    """Return (N,T,H), with output[:,t,:] equal to h_{t+1}; h_0=0."""
    N, T, _ = x.shape
    h = x.new_zeros(N, W.shape[0])  # h_0 = 0, same dtype/device as x
    states = []
    for t in range(T):
        # Row-vector form of h_{t+1} = W h_t + U x_t + b
        h = h @ W.T + x[:, t, :] @ U.T + b
        states.append(h)
    return torch.stack(states, dim=1)
''',
    "make_conv_kernel": '''def make_conv_kernel(W, T):
    """Build the (H,H,T) kernel for causal conv1d; T is a power of two."""
    assert T >= 1 and (T & (T - 1)) == 0, "T must be a positive power of two"
    H = W.shape[0]
    # Divide and conquer: from the block [I, ..., W^{m-1}] and W^m, get
    # [W^m, ..., W^{2m-1}] = W^m @ block, then square W^m. log2(T) steps.
    powers = torch.eye(H, dtype=W.dtype, device=W.device).unsqueeze(0)  # (1,H,H)
    W_m = W
    while powers.shape[0] < T:
        powers = torch.cat([powers, W_m @ powers], dim=0)
        W_m = W_m @ W_m
    # conv1d is cross-correlation: the last tap multiplies the newest input,
    # so K[:, :, j] = W^{T-1-j} (time-reversed powers).
    return powers.flip(0).permute(1, 2, 0).contiguous()
''',
    "conv_ssm_forward": '''def conv_ssm_forward(W, U, b, x):
    """Compute all h_1,...,h_T by causal dense conv1d."""
    T = x.shape[1]
    s = x @ U.T + b                           # (N,T,H): s_t = U x_t + b, bias at every step
    s = F.pad(s.transpose(1, 2), (T - 1, 0))  # (N,H,2T-1): causal left padding
    K = make_conv_kernel(W, T)                # (H,H,T)
    return F.conv1d(s, K).transpose(1, 2)     # (N,T,H)
''',
    "make_diag_depthwise_kernel": '''def make_diag_depthwise_kernel(W, T):
    """Build an (H,1,T) causal conv1d kernel; W is diagonal."""
    r = torch.diagonal(W)                                              # (H,)
    exponents = torch.arange(T - 1, -1, -1, device=W.device, dtype=W.dtype)
    # K[i, 0, j] = r_i^{T-1-j}
    return (r.unsqueeze(1) ** exponents.unsqueeze(0)).unsqueeze(1)
''',
    "diag_conv_ssm_forward": '''def diag_conv_ssm_forward(W, U, b, x):
    """Compute all states by depthwise conv1d; W is diagonal."""
    T, H = x.shape[1], W.shape[0]
    s = x @ U.T + b
    s = F.pad(s.transpose(1, 2), (T - 1, 0))
    K = make_diag_depthwise_kernel(W, T)                 # (H,1,T)
    return F.conv1d(s, K, groups=H).transpose(1, 2)      # each channel has its own filter
''',
    "diag_unrolled_ssm_forward": '''def diag_unrolled_ssm_forward(W, U, b, x):
    """Compute all states by elementwise recurrence; W is diagonal."""
    N, T, _ = x.shape
    r = torch.diagonal(W)                 # (H,)
    h = x.new_zeros(N, r.shape[0])
    states = []
    for t in range(T):
        h = h * r + x[:, t, :] @ U.T + b  # O(H) instead of O(H^2) per step
        states.append(h)
    return torch.stack(states, dim=1)
''',
}

# Extra cell: the matched CPU/GPU grid the GPU notebook asks both notebooks to rerun.
MATCHED_MD = "### Matched CPU/GPU grid\n\nSame dimensions in both notebooks: `H_values = [4, 16, 32]`, `T_values = [8, 32, 128]`, `N=8`, `D=16`."
MATCHED_CODE = """matched_results = run_benchmark(unrolled_ssm_forward, conv_ssm_forward,
                                [4, 16, 32], [8, 32, 128], N=8, D=16)
"""


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def fill(nb):
    filled = set()
    cells = []
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "raise NotImplementedError" in src:
            name = src.split("def ", 1)[1].split("(", 1)[0]
            cell["source"] = SOLUTIONS[name]
            filled.add(name)
        cells.append(cell)
        # insert the matched-grid cells right after the dense benchmark cell
        if cell["cell_type"] == "code" and src.rstrip().endswith(
            "results = run_benchmark(unrolled_ssm_forward, conv_ssm_forward, H_values, T_values)"
        ):
            cells.append({"cell_type": "markdown", "metadata": {}, "source": MATCHED_MD})
            cells.append(code_cell(MATCHED_CODE))
    nb["cells"] = cells
    return filled


def execute(nb, tag):
    """Run code cells in order in one namespace, attaching stdout and figures."""
    ns = {"__name__": "__main__"}
    fig_no = 0
    current = []

    def show(*a, **k):
        nonlocal fig_no
        for num in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
            fig_no += 1
            (OUT / f"{tag}_fig{fig_no:02d}.png").write_bytes(buf.getvalue())
            current.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(buf.getvalue()).decode()}})
        plt.close("all")

    plt.show = show
    ok = True
    count = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        cell["execution_count"] = count
        current = []
        stdout = io.StringIO()
        err = None
        try:
            with contextlib.redirect_stdout(stdout):
                exec(compile("".join(cell["source"]), f"<{tag} cell {count}>", "exec"), ns)
        except Exception as exc:
            err = exc
            tb = traceback.format_exc()
        outputs = []
        if stdout.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": stdout.getvalue()})
            print(stdout.getvalue(), end="")
        outputs += current
        if err is not None:
            outputs.append({"output_type": "error", "ename": type(err).__name__,
                            "evalue": str(err), "traceback": tb.splitlines()})
            print(tb)
            ok = False
        cell["outputs"] = outputs
        if not ok:
            break
    return ok


def main():
    OUT.mkdir(exist_ok=True)
    status = {}
    for kind in ("cpu", "gpu"):
        print(f"\n################ {kind} notebook ################")
        nb = json.loads((HERE / f"q_coding_ssm_forward_{kind}.ipynb").read_text())
        print("filled:", sorted(fill(nb)))
        status[kind] = execute(nb, kind)
        (HERE / f"q_coding_ssm_forward_{kind}_solved.ipynb").write_text(json.dumps(nb, indent=1))
    print("\nstatus:", status)
    raise SystemExit(0 if all(status.values()) else 1)


if __name__ == "__main__":
    main()
