import matplotlib as _mpl
_mpl.use("Agg")
import matplotlib.pyplot as _plt
_FIG_COUNT = [0]
_CELL = [0]
def _save_figs(*args, **kwargs):
    for num in _plt.get_fignums():
        fig = _plt.figure(num)
        _FIG_COUNT[0] += 1
        path = r"/Users/mouchenmou/Desktop/ZCY-s-website/docs/笔记本/CS182 深度神经网络/Homework/HW11/code/outputs/scaling_laws" + f"/cell{_CELL[0]:02d}_fig{_FIG_COUNT[0]:02d}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        print(f"[figure saved] {path}")
    _plt.close("all")
_plt.show = _save_figs


# ===== cell 1 =====
_CELL[0] = 1
print('\n===== cell 1 =====', flush=True)

import numpy as np
import matplotlib.pyplot as plt
import torch

_save_figs()


# ===== cell 3 =====
_CELL[0] = 3
print('\n===== cell 3 =====', flush=True)

np.random.seed(0)
N = 10000 # number of data samples
D = 16  # input dimension
sigma = 5 # noise std

X_train = np.random.randn(10_000,D) # gaussian inputs for training data
X_test = np.random.randn(1_000,D) # gaussian inputs for test data
w_true = np.random.randn(D,D) # ground truth weight
y_train = X_train @ w_true + sigma * np.random.randn(10_000,D) # noisy outputs training data
y_test = X_test @ w_true + sigma * np.random.randn(1_000,D) # noisy outputs test data

def analytical_solution(X, y, n):
    pseudo_inv_X = np.linalg.pinv(X[:n, :], rcond=0) # pseudo-inverse of X
    w_analytical = pseudo_inv_X @ y[:n, :] # analytical solution
    return w_analytical

def compute_mse(X, y, w):
    y_pred = X @ w # predicted outputs
    mse = np.mean((y - y_pred)**2) # mean squared error
    return mse

def compute_losses(X_train, y_train, X_test, y_test, N):
    train_losses = []
    test_losses = []
    ns = list(range(1, N+1))
    for n in ns:
        w_analytical = analytical_solution(X_train, y_train, n)
        train_mse = compute_mse(X_train, y_train, w_analytical)
        test_mse = compute_mse(X_test, y_test, w_analytical)
        train_losses.append(train_mse)
        test_losses.append(test_mse)
    return ns, train_losses, test_losses

_save_figs()


# ===== cell 4 =====
_CELL[0] = 4
print('\n===== cell 4 =====', flush=True)

def run_sgd(iters, batch_size, lr):
    np.random.seed(0)
    w_init = np.random.randn(D, D)

    test_sgd_mse = []
    train_sgd_mse = []

    w = w_init
    for i in range(iters):
        idx = np.random.randint(0, N, batch_size)
        x = X_train[idx]
        y = y_train[idx]
        grad = (2/batch_size) * (x.T @ x @ w - x.T @ y)  # shape (D, 1)

        w = w - lr * grad
        train_mse = compute_mse(x, y, w)
        test_mse = compute_mse(X_test, y_test, w)
        test_sgd_mse.append(test_mse)
        train_sgd_mse.append(train_mse)

    return w, train_sgd_mse, test_sgd_mse

_save_figs()


# ===== cell 5 =====
_CELL[0] = 5
print('\n===== cell 5 =====', flush=True)

w, train_sgd_mse, test_sgd_mse = run_sgd(iters=100, batch_size=32, lr=0.01)

plt.figure(figsize=(10, 6))
plt.plot(train_sgd_mse, label='Train Loss')
plt.plot(test_sgd_mse, label='Test Loss')
plt.xlabel('Number of Training Iterations')
plt.ylabel('Squared Error')
plt.legend()

_save_figs()


# ===== cell 7 =====
_CELL[0] = 7
print('\n===== cell 7 =====', flush=True)

plt.figure(figsize=(10, 6))
train_sgd_mse_res = [mse - sigma**2 for mse in train_sgd_mse]
test_sgd_mse_res = [mse - sigma**2 for mse in test_sgd_mse]
plt.plot(train_sgd_mse_res, label='Train Loss')
plt.plot(test_sgd_mse_res, label='Test Loss')
plt.yscale('log')
plt.xlabel('Number of Training Iterations')
plt.ylabel(r'Squared Error - $\sigma^2$')
plt.legend()

_save_figs()


# ===== cell 9 =====
_CELL[0] = 9
print('\n===== cell 9 =====', flush=True)

batch_sizes = [2, 4, 16, 64, 256, 1024, 2048]


def sweep(final_loss_fn, lrs, batch_sizes=batch_sizes):
    """losses[i, j] = final test loss for batch_sizes[i] and lrs[j]."""
    losses = np.full((len(batch_sizes), len(lrs)), np.inf)
    for i, bs in enumerate(batch_sizes):
        for j, lr in enumerate(lrs):
            with np.errstate(all='ignore'):
                val = final_loss_fn(bs, lr)
            losses[i, j] = val if np.isfinite(val) else np.inf
    return losses


def optimal_lrs(losses, lrs, tol=0.02):
    """Best LR per batch size, plus the geometric mean of all LRs within `tol` of the best loss."""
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

_save_figs()


# ===== cell 11 =====
_CELL[0] = 11
print('\n===== cell 11 =====', flush=True)

N = 10000 # number of data samples
D = 4  # input dimension
sigma = 2 # noise std

np.random.seed(0)
X_train = np.random.randn(10_000,D) # gaussian inputs for training data
X_test = np.random.randn(1_000,D) # gaussian inputs for test data
W1_true = np.random.randn(D,D) # ground truth weight
W2_true = np.random.randn(D,D) # ground truth weight
y_train = np.maximum(0, X_train @ W1_true) @ W2_true + sigma * np.random.randn(10_000,D) # noisy outputs training data
y_test = np.maximum(0, X_test @ W1_true) @ W2_true + sigma * np.random.randn(1_000,D) # noisy outputs test data

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

def model_inst(D):
    model = torch.nn.Sequential(
        torch.nn.Linear(D, D),
        torch.nn.ReLU(),
        torch.nn.Linear(D, D)
    )

    loss_fn = torch.nn.MSELoss()
    return model, loss_fn

def train_mlp_sgd(iters, batch_size, lr, opt='SGD'):
    torch.manual_seed(0)
    np.random.seed(0)
    model, loss_fn = model_inst(D)
    if opt == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        scheduler = None
    elif opt == 'Adam':
        # TODO (Q3): Adam with betas=(0.5, 0.5) and weight_decay=0.001, and a learning-rate schedule:
        # linear warmup for the first 10 steps, then cosine decay for the remaining iters - 10 steps.
        # Hint: torch.optim.lr_scheduler.LinearLR, CosineAnnealingLR and SequentialLR.
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.5, 0.5), weight_decay=0.001)
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=10)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters - 10)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[10])
    else:
        raise ValueError("Optimizer not recognized")

    test_sgd_mse = []
    train_sgd_mse = []

    for i in range(iters):
        idx = np.random.randint(0, N, batch_size)
        x = torch.tensor(X_train[idx], dtype=torch.float32)
        y = torch.tensor(y_train[idx], dtype=torch.float32)
        
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        test_sgd_mse.append(loss_fn(model(X_test), y_test).item())
        train_sgd_mse.append(loss_fn(model(x), y).item())

    return train_sgd_mse, test_sgd_mse

mlp_train_mse, mlp_test_mse = train_mlp_sgd(iters=100, batch_size=256, lr=0.1)

plt.figure(figsize=(10, 6))
plt.plot(mlp_train_mse, label='Train Loss')
plt.plot(mlp_test_mse, label='Test Loss')
plt.xlabel('Number of Training Iterations')
plt.ylabel('Squared Error')
plt.legend()

_save_figs()


# ===== cell 13 =====
_CELL[0] = 13
print('\n===== cell 13 =====', flush=True)

eps = 0.57
mlp_train_mse_res = [mse - (sigma**2 + eps) for mse in mlp_train_mse]
mlp_test_mse_res = [mse - (sigma**2 + eps) for mse in mlp_test_mse]

plt.figure(figsize=(10, 6))
plt.plot(mlp_train_mse_res, label='Train Loss')
plt.plot(mlp_test_mse_res, label='Test Loss')
plt.xlabel('Number of Training Iterations')
plt.ylabel(r'Squared Error - $\sigma^2$')
plt.yscale('log')
plt.legend()

_save_figs()


# ===== cell 14 =====
_CELL[0] = 14
print('\n===== cell 14 =====', flush=True)

def mlp_final_loss(opt):
    def fn(bs, lr, iters=100):
        _, test_mse = train_mlp_sgd(iters=iters, batch_size=bs, lr=lr, opt=opt)
        return np.mean(test_mse[-10:])
    return fn


lrs_mlp = 1e-3 * 1.25 ** np.arange(40)
losses_mlp = sweep(mlp_final_loss('SGD'), lrs_mlp)
best_mlp, avg_mlp = plot_sweep(losses_mlp, lrs_mlp, 'MLP + SGD', ceiling=12, floor=sigma**2 + eps)

_save_figs()


# ===== cell 16 =====
_CELL[0] = 16
print('\n===== cell 16 =====', flush=True)

lrs_adam = 1e-4 * 1.25 ** np.arange(48)
losses_adam = sweep(mlp_final_loss('Adam'), lrs_adam)
best_adam, avg_adam = plot_sweep(losses_adam, lrs_adam, 'MLP + Adam', ceiling=12, floor=sigma**2 + eps)

_save_figs()


# ===== cell 17 =====
_CELL[0] = 17
print('\n===== cell 17 =====', flush=True)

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

_save_figs()
