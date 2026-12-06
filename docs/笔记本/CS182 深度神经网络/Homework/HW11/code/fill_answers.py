"""Fill the TODOs of the two HW11 notebooks and write *_solved.ipynb next to them."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def save(nb, name):
    for c in nb["cells"]:
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    (HERE / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def src(nb, i):
    return "".join(nb["cells"][i]["source"])


def insert_after(text, anchor, code):
    assert text.count(anchor) == 1, f"anchor not unique: {anchor[:40]!r}"
    return text.replace(anchor, anchor + code)


def insert_before(text, anchor, code):
    assert text.count(anchor) == 1, f"anchor not unique: {anchor[:40]!r}"
    return text.replace(anchor, code + anchor)


# --------------------------------------------------------------------------
# Q2: hand-designed transformers
# --------------------------------------------------------------------------
nb = load("q_hand_transformer.ipynb")

INIT = """\
        self.Qm = nn.Linear(in_dim, qk_dim, bias=False)
        self.Km = nn.Linear(in_dim, qk_dim, bias=False)
        self.Vm = nn.Linear(in_dim, v_dim, bias=False)
"""
FORWARD = """\
        if self.pos is not None:
            positions = torch.arange(seq.shape[0], device=seq.device)
            seq = torch.cat([seq, self.pos(positions)], dim=-1)
        Q = self.Qm(seq)  # (seq_len, qk_dim)
        K = self.Km(seq)  # (seq_len, qk_dim)
        V = self.Vm(seq)  # (seq_len, v_dim)
        # Row i holds the scores of query i against every key
        scores = Q @ K.T / math.sqrt(self.d_k)
        attn = torch.softmax(scores, dim=-1)
        out = attn @ V
"""
s = src(nb, 5)
s = insert_after(s, "linear projection without bias\n        " + "#" * 72 + "\n", INIT)
s = insert_after(s, "concatenated to the input sequence.\n        " + "#" * 97 + "\n", FORWARD)
nb["cells"][5]["source"] = s

END = "############################################ END OF YOUR CODE"

CONTENT = """\
# Keys and queries are both (scaled) one-hot token identities, so a query's dot
# product is large only with keys holding the same token. Values copy the token.
Km = 10.0 * np.eye(3)
Qm = 10.0 * np.eye(3)
Vm = np.eye(3)
"""
nb["cells"][8]["source"] = insert_before(src(nb, 8), END, CONTENT)

POSITION = """\
# One-hot positional encodings: row p of `pos` is e_p.
pos = np.eye(4)
# Input layout: [token (3 dims) | position (4 dims)]
# Key: large only for the item sitting at position 0.
Km = np.zeros((7, 1))
Km[3, 0] = 10.0
# Query: the same positive constant for every position (each position is one-hot).
Qm = np.zeros((7, 1))
Qm[3:, 0] = 10.0
# Value: copy the token content, drop the position.
Vm = np.zeros((7, 3))
Vm[:3, :] = np.eye(3)
"""
nb["cells"][13]["source"] = insert_before(src(nb, 13), END, POSITION)

UNIQUE = """\
# Input layout: [A, B, C, CLS | pos_0 ... pos_4]  (4 + 5 = 9 dims)
# qk layout:    [A, B, C | offset | pos_1 ... pos_4]  (8 dims)
c = 40.0
pos = np.eye(5)

Km = np.zeros((9, 8))
Km[0:3, 0:3] = np.eye(3)   # key advertises its token ...
Km[3, 3] = 0.5             # ... CLS advertises a medium-sized "offset" score ...
Km[5:9, 4:8] = np.eye(4)   # ... and every key advertises its position

Qm = np.zeros((9, 8))
Qm[0:3, 0:3] = c * np.eye(3)    # look for the same token (+c)
Qm[0:3, 3] = c                  # every real token also looks at CLS (+c/2)
Qm[5:9, 4:8] = -c * np.eye(4)   # but NOT at its own position (-c cancels the +c)

# Scores: duplicate elsewhere = c, CLS = c/2, itself = 0, different token = 0.
# Unique token -> attends CLS -> +1.  Repeated token -> attends its duplicate -> -1.
Vm = np.zeros((9, 1))
Vm[0:3, 0] = -1.0
Vm[3, 0] = 1.0
"""
nb["cells"][21]["source"] = insert_before(src(nb, 21), "#" * 44 + " END OF YOUR CODE", UNIQUE)
# run the optional test on more than one random sequence
nb["cells"][21]["source"] = nb["cells"][21]["source"].replace("for i in range(1):", "for i in range(200):")

save(nb, "q_hand_transformer_solved.ipynb")

# --------------------------------------------------------------------------
# Q3: scaling laws
# --------------------------------------------------------------------------
nb = load("scaling_laws.ipynb")

Q1 = """\
batch_sizes = [2, 4, 16, 64, 256, 1024, 2048]


def sweep(final_loss_fn, lrs, batch_sizes=batch_sizes):
    \"\"\"losses[i, j] = final test loss for batch_sizes[i] and lrs[j].\"\"\"
    losses = np.full((len(batch_sizes), len(lrs)), np.inf)
    for i, bs in enumerate(batch_sizes):
        for j, lr in enumerate(lrs):
            with np.errstate(all='ignore'):
                val = final_loss_fn(bs, lr)
            losses[i, j] = val if np.isfinite(val) else np.inf
    return losses


def optimal_lrs(losses, lrs, tol=0.02):
    \"\"\"Best LR per batch size, plus the geometric mean of all LRs within `tol` of the best loss.\"\"\"
    best, avg = [], []
    for row in losses:
        best.append(lrs[np.argmin(row)])
        avg.append(np.exp(np.mean(np.log(lrs[row <= row.min() * (1 + tol)]))))
    return np.array(best), np.array(avg)


def plot_sweep(losses, lrs, title, ceiling, floor=None, batch_sizes=batch_sizes):
    best, avg = optimal_lrs(losses, lrs)
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))
    for row, bs, b in zip(losses, batch_sizes, best):
        line, = axs[0].plot(lrs, np.minimum(row, ceiling), marker='o', ms=3, label=f'batch size {bs}')
        axs[0].plot([b], [row.min()], marker='*', ms=14, color=line.get_color(), mec='k')
    axs[0].set_xscale('log')
    if floor is not None:
        axs[0].axhline(floor, color='gray', ls=':', lw=1)
    axs[0].set_xlabel('Learning rate')
    axs[0].set_ylabel(f'Final test MSE (clipped at {ceiling})')
    axs[0].set_title(f'{title}: learning rate vs. MSE')
    axs[0].legend()

    axs[1].plot(batch_sizes, best, marker='o', label='optimal LR (argmin)')
    axs[1].plot(batch_sizes, avg, marker='s', ls='--', label='mean LR within 2% of optimal loss')
    ref = np.array(batch_sizes, dtype=float)
    axs[1].plot(ref, avg[0] * ref / ref[0], color='gray', ls=':', label='linear reference (LR ∝ B)')
    axs[1].plot(ref, avg[0] * np.sqrt(ref / ref[0]), color='gray', ls='-.', label='sqrt reference (LR ∝ √B)')
    axs[1].set_xscale('log', base=2)
    axs[1].set_yscale('log')
    axs[1].set_ylim(best.min() / 3, best.max() * 6)
    axs[1].set_xlabel('Batch size')
    axs[1].set_ylabel('Optimal learning rate')
    axs[1].set_title(f'{title}: batch size vs. optimal learning rate')
    axs[1].legend()
    fig.tight_layout()

    print(title)
    for bs, b, a, row in zip(batch_sizes, best, avg, losses):
        edge = ' (AT SWEEP BOUNDARY!)' if b in (lrs[0], lrs[-1]) else ''
        print(f'  batch size {bs:5d}: optimal lr = {b:.5f}, mean lr within 2% = {a:.5f}, best test MSE = {row.min():.4f}{edge}')
    return best, avg


def lstsq_final_loss(bs, lr, iters=100):
    _, _, test_mse = run_sgd(iters=iters, batch_size=bs, lr=lr)
    return np.mean(test_mse[-10:])  # average the last 10 iterations to reduce noise


lrs_lstsq = 1e-4 * 1.25 ** np.arange(48)
losses_lstsq = sweep(lstsq_final_loss, lrs_lstsq)
best_lstsq, avg_lstsq = plot_sweep(losses_lstsq, lrs_lstsq, 'Least squares + SGD', ceiling=60, floor=sigma**2)
"""
nb["cells"][9]["source"] = Q1

ADAM = """\
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.5, 0.5), weight_decay=0.001)
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=10)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters - 10)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[10])
"""
s = src(nb, 11)
lines = s.splitlines(keepends=True)
idx = [k for k, l in enumerate(lines) if "raise NotImplementedError" in l]
assert len(idx) == 1
lines[idx[0]] = ADAM
nb["cells"][11]["source"] = "".join(lines)

Q2 = """\
def mlp_final_loss(opt):
    def fn(bs, lr, iters=100):
        _, test_mse = train_mlp_sgd(iters=iters, batch_size=bs, lr=lr, opt=opt)
        return np.mean(test_mse[-10:])
    return fn


lrs_mlp = 1e-3 * 1.25 ** np.arange(40)
losses_mlp = sweep(mlp_final_loss('SGD'), lrs_mlp)
best_mlp, avg_mlp = plot_sweep(losses_mlp, lrs_mlp, 'MLP + SGD', ceiling=12, floor=sigma**2 + eps)
"""
nb["cells"][14]["source"] = Q2

Q3 = """\
lrs_adam = 1e-4 * 1.25 ** np.arange(48)
losses_adam = sweep(mlp_final_loss('Adam'), lrs_adam)
best_adam, avg_adam = plot_sweep(losses_adam, lrs_adam, 'MLP + Adam', ceiling=12, floor=sigma**2 + eps)
"""
nb["cells"][16]["source"] = Q3

SUMMARY = """\
# Fit log(optimal LR) = a * log(batch size) + b to compare the scaling exponents
print('Scaling exponent a in  optimal_lr ∝ batch_size^a  (least-squares fit in log-log space)')
for name, avg in [('Least squares + SGD', avg_lstsq), ('MLP + SGD', avg_mlp), ('MLP + Adam', avg_adam)]:
    logb = np.log(batch_sizes)
    a_all = np.polyfit(logb, np.log(avg), 1)[0]
    a_small = np.polyfit(logb[:4], np.log(avg[:4]), 1)[0]
    a_large = np.polyfit(logb[3:], np.log(avg[3:]), 1)[0]
    print(f'  {name:20s}: all batch sizes a = {a_all:.2f} | B <= 64: a = {a_small:.2f} | B >= 64: a = {a_large:.2f}')

plt.figure(figsize=(8, 6))
for name, avg in [('Least squares + SGD', avg_lstsq), ('MLP + SGD', avg_mlp), ('MLP + Adam', avg_adam)]:
    plt.plot(batch_sizes, avg, marker='o', label=name)
plt.xscale('log', base=2)
plt.yscale('log')
plt.xlabel('Batch size')
plt.ylabel('Optimal learning rate')
plt.title('Batch size vs. optimal learning rate (all three settings)')
plt.legend()
"""
nb["cells"][17]["source"] = SUMMARY

save(nb, "scaling_laws_solved.ipynb")
print("wrote q_hand_transformer_solved.ipynb, scaling_laws_solved.ipynb")
