"""Write the Question 1-7 answers into the *_solved.ipynb notebooks (in place).

The answers quote the timings from the run recorded in those notebooks
(Apple M5, PyTorch 2.15.0, 4 CPU threads, MPS, float32). If you re-run
solve_and_run.py the timings change, so re-check the numbers quoted here.

Usage:  python3 fill_answers.py      (idempotent)
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
MARK = "\n\n**Answer.** "

ANSWERS = {
    "Question 1": r"""The maximum absolute differences were $0$ for $T=1$, $1.49\times10^{-8}$ for $T=2$ and $2.98\times10^{-8}$ for $T=8$ (float32, CPU).

The two methods are algebraically identical but evaluate the same sum in a different order. The recurrence applies $W$ repeatedly, $W(W(\cdots)+s_{t-1})+s_t$, while the convolution first forms the powers $W^k$ explicitly and then sums $\sum_j W^{t-j}s_j$. Floating-point addition and multiplication are not associative, so each ordering rounds differently. The differences are of the size expected for float32 (machine epsilon $\approx1.2\times10^{-7}$ times values of magnitude $\sim0.1$). For $T=1$ both methods compute exactly $s_0$ (the kernel is the identity), so the difference is exactly zero.""",
    "Question 2": r"""- Input projection $s_t=Ux_t+b$: $O(NTDH)$.
- Recurrent update $Wh_t$: $O(NH^2)$ per step, $O(NTH^2)$ in total.
- Total: $O(NTH(D+H))$.

The hidden-state update is the sequential part: $h_{t+1}$ needs $h_t$, so there is a dependency chain of length $T$. The input projection has no time dependency and could be done for all $t$ at once; within one step the work is parallel over the batch and over hidden units.""",
    "Question 3": r"""**Kernel construction.** The kernel holds $W^0,\dots,W^{T-1}$. With doubling, each new power costs one $H\times H$ matrix product, so the work is $O(TH^3)$ (plus $O(H^3\log T)$ for the squarings), in only $O(\log T)$ sequential stages. Memory is $O(TH^2)$. Both are independent of $N$, since the kernel is shared across the batch.

**Direct convolution.** Each of the $N\cdot T$ output positions has $H$ output channels, each summing over $H$ input channels and $T$ taps: $O(NH^2T^2)$. (With causal padding about half of the taps hit zeros, but a direct convolution still evaluates them; this only changes the constant.)

**Input projection.** $O(NTDH)$, as before.

Total: $O(NTDH+TH^3+NH^2T^2)$ work and $O(TH^2)$ extra storage. An FFT-based convolution would replace the $T^2$ by $T\log T$, but `conv1d` is a direct convolution.""",
    "Question 4": r"""| | Recurrence | Dense convolution |
|---|---|---|
| Arithmetic work | $O(NTDH+NTH^2)$ | $O(NTDH+TH^3+NH^2T^2)$ |
| Extra storage | none beyond the $O(NH)$ state | $O(TH^2)$ kernel |
| Sequential depth | $T$ steps | $O(\log T)$ for the kernel, $O(1)$ for the convolution |

The recurrence does less arithmetic by roughly a factor of $T$ and needs no kernel, but its $T$ steps cannot run in parallel. Each step is a small matrix product that is parallel only over the batch and hidden units, so on a CPU SIMD and multiple threads have little to work with and the per-step Python/dispatch overhead dominates for small $H$. On a GPU each step is a separate kernel launch.

The convolution does more arithmetic and stores the kernel, but all $N\cdot T\cdot H$ outputs are independent, so the work vectorizes and spreads across CPU threads or GPU cores in a single call.

So convolution is favoured when overhead and parallelism dominate (small $H$, moderate $T$, GPU), and recurrence when arithmetic dominates (large $H$ and $T$, especially on CPU).""",
    "Question 5": r"""Setup: Apple M5, PyTorch 2.15.0, 4 CPU threads, float32, $N=8$, $D=16$, mean of 3 repeats after 1 warmup.

**Measured (default grid, ms):**

| H | T=8 rec / conv | T=32 rec / conv | T=128 rec / conv |
|---|---|---|---|
| 2 | 0.026 / 0.055 | 0.094 / 0.078 | 0.358 / 0.075 |
| 8 | 0.024 / 0.048 | 0.090 / 0.062 | 0.349 / 0.121 |
| 32 | 0.028 / 0.068 | 0.109 / 0.123 | 0.415 / 0.671 |

- **Recurrence** grows linearly in $T$ (about $\times3.8$ for each $\times4$ in $T$) and barely changes with $H$ (0.358 ms at $H=2$ vs 0.415 ms at $H=32$, $T=128$). That is about 3 µs per step: at these sizes the time is per-step overhead, not the $O(NH^2)$ arithmetic.
- **Convolution** is almost flat in $T$ at $H=2$ (0.055 → 0.075 ms), i.e. call overhead dominates. At $H=32$ it grows from 0.123 to 0.671 ms between $T=32$ and $T=128$ ($\times5.4$): the $T^2$ term is starting to show but has not reached the asymptotic $\times16$.
- **Crossover.** Recurrence wins at $T=8$ for every $H$. Convolution wins for $T\ge32$ when $H\le8$ (up to $4.8\times$ at $H=2$, $T=128$; in the matched grid also at $H=16$, 0.218 vs 0.369 ms). At $H=32$ recurrence wins again (0.415 vs 0.671 ms at $T=128$).

**Asymptotics vs. measurement.** Asymptotically the recurrence must win on CPU, since $NH^2T^2\gg NTH^2$. The convolution wins here only because the grid is small enough that fixed per-step overhead dominates the recurrence while the convolution does everything in one vectorized call. In a separate larger run with my own script (`ssm_forward.py`, $N=32$) the convolution was about $15\times$ slower at $H=64$, $T=256$ (26.4 vs 1.76 ms), consistent with the $H^2T^2$ scaling.""",
    "Question 6": r"""Setup: Apple M5 with the MPS backend, PyTorch 2.15.0, float32, matched grid $H\in\{4,16,32\}$, $T\in\{8,32,128\}$, $N=8$, $D=16$, 4 CPU threads; timings synchronized and including kernel construction.

**Measured (ms):**

| H | T | CPU rec | CPU conv | MPS rec | MPS conv |
|---|---|---|---|---|---|
| 4 | 8 | 0.025 | 0.053 | 0.377 | 0.299 |
| 4 | 32 | 0.095 | 0.058 | 1.210 | 0.458 |
| 4 | 128 | 0.341 | 0.088 | 4.094 | 0.607 |
| 16 | 8 | 0.025 | 0.058 | 0.311 | 0.255 |
| 16 | 32 | 0.098 | 0.094 | 1.053 | 0.439 |
| 16 | 128 | 0.369 | 0.218 | 3.902 | 0.814 |
| 32 | 8 | 0.028 | 0.069 | 0.431 | 0.398 |
| 32 | 32 | 0.107 | 0.131 | 1.050 | 0.563 |
| 32 | 128 | 0.414 | 0.651 | 3.974 | 1.204 |

- **Device overhead.** The recurrence is about $10\times$ slower on MPS than on CPU (≈4.0 vs ≈0.37 ms at $T=128$), roughly 31 µs per step instead of 3 µs. It is linear in $T$ and independent of $H$: the cost is launching $T$ tiny GPU operations, not arithmetic.
- **Parallelism.** On MPS the convolution beats the recurrence at every matched point, and its advantage grows with $T$ (from $1.1$–$1.3\times$ at $T=8$ to $6.7\times$ at $H=4$, $T=128$), because it replaces $T$ launches by a few and its time grows only slowly with $T$ (0.30 → 0.61 ms for a $16\times$ longer sequence at $H=4$).
- **Arithmetic work and kernel construction.** The advantage shrinks as $H$ grows ($6.7\times$, $4.8\times$, $3.3\times$ at $T=128$ for $H=4,16,32$). In the default GPU grid at $H=64$ the two are essentially tied (3.81 vs 4.03 ms at $T=128$, 1.21 vs 1.17 ms at $T=32$): the $O(TH^3)$ kernel and $O(NH^2T^2)$ convolution are catching up.
- **CPU vs GPU.** At these small sizes the CPU is faster than MPS for both methods at every matched point (e.g. convolution at $H=32$, $T=128$: 0.651 vs 1.204 ms). The problems are too small to amortize GPU launch overhead.

There is no universal winner: the GPU makes convolution the better of the two methods on that device, but not faster than the CPU at this scale, and the convolution's advantage disappears as $H$ and $T$ grow.""",
    "Question 7": r"""**Arithmetic work and storage.** With $W=\mathrm{diag}(r)$:

| | Dense | Diagonal |
|---|---|---|
| Recurrent update | $O(NTH^2)$ | $O(NTH)$ (elementwise $h\odot r$) |
| Kernel construction | $O(TH^3)$ | $O(TH)$ (elementwise powers $r_i^k$, no matrix products) |
| Kernel storage | $O(TH^2)$ | $O(TH)$ |
| Direct convolution | $O(NH^2T^2)$ | $O(NHT^2)$ (depthwise, `groups=H`) |

Input projection stays $O(NTDH)$ in both.

**Measured on MPS (ms, $N=8$, $D=16$):**

| H | T=8 rec / conv | T=32 rec / conv | T=128 rec / conv |
|---|---|---|---|
| 4 | 0.500 / 0.143 | 1.517 / 0.222 | 2.369 / 0.132 |
| 16 | 0.241 / 0.086 | 0.685 / 0.097 | 2.401 / 0.135 |
| 64 | 0.466 / 0.167 | 1.124 / 0.232 | 2.414 / 0.150 |

The depthwise convolution is faster at all nine points: about $3\times$ at $T=8$ and $16$–$18\times$ at $T=128$. Its time is almost flat in both $T$ and $H$ (0.09–0.23 ms), so it is overhead-dominated, while the recurrence is still linear in $T$ because it still launches $T$ sequential operations. Compared with the dense case at $H=64$, $T=128$, the convolution dropped from 3.81 ms to 0.15 ms, since the $O(TH^3)$ kernel and the $H^2$ factor are gone.

**Is the convolution always faster? No.** These measurements cover one small grid on one GPU backend. A direct depthwise convolution costs $O(NHT^2)$ against $O(NTH)$ for the recurrence, so for long enough sequences the recurrence must win. On CPU, in a separate run with my own script (`ssm_forward.py`, $N=32$, $H\in\{64,256\}$, $T=32$–$256$), the depthwise convolution was $3$–$10\times$ slower than the elementwise recurrence (e.g. 20.4 vs 2.1 ms at $H=256$, $T=256$).

The $T^2$ belongs to *direct* convolution, which is what `conv1d` computes. An FFT-based convolution would cost $O(NHT\log T)$ and keep the parallelism, but that is a different algorithm and was not measured here.""",
}


def main():
    for kind in ("cpu", "gpu"):
        path = HERE / f"q_coding_ssm_forward_{kind}_solved.ipynb"
        nb = json.loads(path.read_text())
        done = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "markdown":
                continue
            src = "".join(cell["source"]).split(MARK)[0].rstrip()
            for key, answer in ANSWERS.items():
                if src.startswith(f"### {key}\n"):
                    cell["source"] = src + MARK + answer
                    done.append(key)
        path.write_text(json.dumps(nb, indent=1))
        print(kind, "filled:", done)


if __name__ == "__main__":
    main()
