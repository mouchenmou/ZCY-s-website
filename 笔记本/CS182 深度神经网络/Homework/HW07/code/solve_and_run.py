"""Fill in the TODOs of the HW07 Q4/Q5/Q6 notebooks, execute them locally (no Jupyter
needed) and write  <name>_solved.ipynb  +  outputs/<name>/{log.txt, fig*.png}.

usage: python3 solve_and_run.py [zkc] [rnn] [lastname]
"""
import ast, base64, linecache, contextlib, io, json, os, re, sys, types

os.environ["TQDM_DISABLE"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PAIR = re.compile(r"^([ \t]*#{20,}[ \t]*\n)(?=[ \t]*#{20,}[ \t]*$)", re.M)


def fill(src, *blocks):
    """Insert blocks[i] into the i-th empty TODO box (two consecutive ##### lines)."""
    ms = list(PAIR.finditer(src))
    assert len(ms) == len(blocks), (len(ms), len(blocks))
    for m, b in reversed(list(zip(ms, blocks))):
        src = src[:m.end()] + b.strip("\n") + "\n" + src[m.end():]
    return src


def sub(src, old, new):
    assert old in src, old
    return src.replace(old, new)


# ----------------------------------------------------------------------------- Q4
def patch_zkc(c):
    c[42] = "A_tild = A + np.eye(num_nodes)\n"
    c[44] = ("def get_adjacency_matrix(A_tild):\n"
             "    d_inv_sqrt = 1.0 / np.sqrt(A_tild.sum(axis=1))\n"
             "    return d_inv_sqrt[:, None] * A_tild * d_inv_sqrt[None, :]\n")
    c[48] = "X = np.eye(num_nodes)\n"
    c[52] = sub(c[52], c[52][c[52].index("        self.cache['A'] = A"):], '''\
        self.cache['A'] = A # (batch_size, batch_size)
        self.cache['X'] = (A @ X).T # (input_node_feature_dim, batch_size)

        if W is None:
            W = self.W

        H = W @ self.cache['X'] # (hidden_dim, batch_size)
        H = self.activation(H)
        self.cache['H'] = H # (hidden_dim, batch_size)
        return H.T # (batch_size, hidden_dim)

    def backward_pass(self, optimizer, need_update=True):
        dtanh = 1 - self.cache['H'].T ** 2 # (batch_size, output_dim)
        # optimizer.output contains the gradient from the next layer. It is multiplied by the number of labeled training nodes,
        # so you'll need to divide by optimizer.batch_size to get the average gradient.
        d = np.multiply(optimizer.output, dtanh) # (batch_size, output_dim)

        self.grad = self.cache['A'].T @ d @ self.W # (batch_size, input_dim)

        optimizer.output = self.grad

        dW = d.T @ self.cache['X'].T / optimizer.batch_size # (output_dim, input_node_feature_dim)
        dW_weight_decay = optimizer.weight_decay * self.W / optimizer.batch_size

        if need_update: # Use the gradient descent update rule on W. Remember to include weight decay.
            self.W = self.W - optimizer.learning_rate * (dW + dW_weight_decay)

        return dW + dW_weight_decay # (output_dim, input_node_feature_dim)
''')
    c[58] = ("gnn_layer_output = gnn_layer.forward_pass(A=A_hat,\n"
             "                                          X=X)\n\n"
             "optim(y_pred=sm_layer.forward_pass(X=gnn_layer_output), y_true=labels)\n")
    c[68] = sub(c[68], c[68][c[68].index("        self.layers = []"):], '''\
        self.layers = []
        first_gnn_layer = GNN_Layer(input_dim=input_dim,
                                  output_dim=hidden_dim[0],
                                  name='layer_0')

        self.layers.append(first_gnn_layer)

        for layer in range(1, num_layers):
            gnn_temp = GNN_Layer(input_dim=hidden_dim[layer - 1],
                                 output_dim=hidden_dim[layer],
                                 name=f'layer_{layer}')
            self.layers.append(gnn_temp)

        last_gnn_layer = Softmax_Layer(input_dim=hidden_dim[num_layers - 1],
                               output_dim=output_dim,
                               name='sm_layer')
        self.layers.append(last_gnn_layer)

    def __repr__(self):
        return '\\n'.join([str(layer) for layer in self.layers])

    def embedding(self, A, X):
        H = X
        for layer in self.layers[:-1]:
            H = layer.forward_pass(A, H)
        return H

    def forward_pass(self, A, X):
        H = self.embedding(A, X)
        out = self.layers[-1].forward_pass(H)
        return out
''')
    c[70] = ("gnn_model = GNN(\n    input_dim=num_nodes,\n    output_dim=num_classes,\n"
             "    num_layers=2,\n    hidden_dim=[16, 2],\n)\ngnn_model\n")
    s = c[79]
    s = sub(s, "y_pred = None  # TODO: compute probabilities for all nodes", "y_pred = model.forward_pass(A_hat, X)")
    s = sub(s, "loss_per_node = None  # TODO: compute one cross-entropy per node", "loss_per_node = get_cross_entropy(y_pred, y_true)")
    s = sub(s, "train_loss = None  # TODO: mean over training nodes", "train_loss = loss_per_node[train_nodes].mean()")
    s = sub(s, "test_loss = None  # TODO: mean over test nodes", "test_loss = loss_per_node[test_nodes].mean()")
    c[79] = s


# ----------------------------------------------------------------------------- Q5
GRAD_EXPERIMENT = '''\
# ADDED (not part of the starter notebook): non-interactive version of the slider experiment,
# so that it can be run locally and the numbers can be quoted in the write-up.
def grad_profile(rnn, last_timestep_only, x, y, original, w_scale, b_scale=1.0):
  w = copy.deepcopy(original)
  for k in w:
    w[k][:] *= w_scale if 'weight' in k else b_scale
  rnn.load_state_dict(w)
  model = RecurrentRegressionModel(rnn)
  th.manual_seed(1); model.out_linear.reset_parameters()   # same readout for every setting
  pred, h = model(x)
  loss = loss_fn(pred, y, last_timestep_only)
  grads = [th.linalg.norm(g).item() for g in th.autograd.grad(loss, rnn.h_list)]
  hnorm = th.linalg.norm(h[0], dim=-1).detach().numpy()
  return biggest_eig_magnitude(rnn.linear.weight[:, rnn.input_size:].detach()), hnorm, np.array(grads)

scales = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
nonlins = {'identity': lambda x: x, 'relu': F.relu, 'tanh': th.tanh}
th.manual_seed(0)
x_fix, y_fix = generate_batch(seq_len=10)
for last_only in [True, False]:
  fig, axes = plt.subplots(2, 3, figsize=(16, 8))
  for j, (name, nl) in enumerate(nonlins.items()):
    th.manual_seed(0)
    rnn_ = RNNLayer(1, 16, nonlinearity=nl)
    orig = copy.deepcopy(rnn_.state_dict())
    print(f'\\n=== nonlinearity={name}, last_target_only={last_only} ===')
    for s in scales:
      eig, hnorm, grads = grad_profile(rnn_, last_only, x_fix, y_fix, orig, s)
      print(f'weight_scale={s:<4} max|eig(W_h)|={eig:6.3f}  |h_1|={hnorm[0]:9.3g} |h_10|={hnorm[-1]:9.3g}  '
            f'|dL/dh_t| t=1..10: ' + ' '.join(f'{g:.2e}' for g in grads))
      axes[0, j].plot(np.arange(1, 11), hnorm, marker='o', label=f'scale {s} (|eig|={eig:.2f})')
      axes[1, j].plot(np.arange(1, 11), grads + 1e-12, marker='o', label=f'scale {s}')
    axes[0, j].set(title=f'{name}: hidden state norm', xlabel='timestep t', yscale='log')
    axes[1, j].set(title=f'{name}: |dL/dh_t|', xlabel='timestep t', yscale='log')
    axes[0, j].legend(fontsize=7)
  fig.suptitle(f'last_target_only = {last_only}')
  plt.tight_layout()
  plt.show()
'''


def patch_rnn(c):
    c[6] = fill(c[6], '''\
    # one Linear acting on [x_t, h_{t-1}]: weight = [W^x | W^h], bias = b
    self.linear = nn.Linear(input_size + hidden_size, hidden_size)
''', '''\
    h = th.zeros(x.shape[0], self.hidden_size, device=x.device, dtype=x.dtype)
    for t in range(x.shape[1]):
      h = self.nonlinearity(self.linear(th.cat([x[:, t], h], dim=-1)))
      h_list.append(h)
    last_h = h
''')
    c[10] = fill(c[10], '''\
    self.out_linear = nn.Linear(recurrent_net.hidden_size, output_dim)
''', '''\
    all_h, _ = self.recurrent_net(x)
    out = self.out_linear(all_h)
''')
    c[18] = fill(c[18], '''\
  if last_timestep_only:
    loss = F.mse_loss(pred[:, -1], y[:, -1])
  else:
    loss = F.mse_loss(pred, y)
''')
    c[23] = fill(c[23], '''\
      W = self.rnn.linear.weight[:, self.rnn.input_size:]  # the hidden-to-hidden block W^h
''')
    c[28] = fill(c[28], '''\
    self.layers = nn.ModuleList(
        [RNNLayer(input_size if i == 0 else hidden_size, hidden_size) for i in range(num_layers)])
''', '''\
    out = x
    last_hs = []
    for layer in self.layers:
      out, last_h = layer(out)
      last_hs.append(last_h)
    last_layer_h = out
    last_step_h = th.stack(last_hs, dim=0)
''')
    c[34] += '''
# ADDED: summary of the final training losses (mean of the last 100 batches)
for tag, ls in [('all timesteps', predict_all_losses), ('last timestep only', predict_one_losses)]:
  for name, l in zip(['rnn_1_layer', 'rnn_2_layer'], ls):
    print(f'{tag:>18} | {name}: final loss (mean of last 100 batches) = {np.mean(l[-100:]):.6f}')
'''
    return {25: GRAD_EXPERIMENT}          # extra cells inserted after cell 25


# ----------------------------------------------------------------------------- Q6
def patch_lastname(c):
    c[8] = fill(c[8], '''\
        self.embedding = nn.Embedding(vocab_size, rnn_size)
''', '''\
        if model_type == 'lstm':
            self.lstm = nn.LSTM(rnn_size, rnn_size, num_layers=num_layers,
                                batch_first=True, dropout=dropout)
        else:
            self.rnn = nn.RNN(rnn_size, rnn_size, num_layers=num_layers, nonlinearity='tanh',
                              batch_first=True, dropout=dropout)
''', '''\
        self.drop = nn.Dropout(dropout)
        self.output = nn.Linear(rnn_size, n_categories)
''', '''\
        out = rnn_out.gather(1, last_pos.view(-1, 1, 1).expand(-1, 1, self.rnn_size)).squeeze(1)
''')
    c[17] = fill(c[17], "    return all_letters.find(letter)\n")
    hp = os.environ.get("HP", "128,2,0.2,2e-3,64").split(",")
    for k, old, new in [("hidden_size", "32", hp[0]), ("num_layers", "1", hp[1]), ("dropout", "0.0", hp[2]),
                        ("lr", "1e-3", hp[3]), ("batch_size", "64", hp[4])]:
        c[31] = sub(c[31], f"\n{k} = {old}\n", f"\n{k} = {new}\n")
    c[42] = fill(c[42], 'name = "Zhang"\n')


JOBS = {"zkc": ("q_zkc", patch_zkc), "rnn": ("q_rnn_and_grad", patch_rnn), "lastname": ("q_rnn_last_name", patch_lastname)}


# ----------------------------------------------------------------------------- runner
def stub_modules():
    def mod(name, **kw):
        m = sys.modules.get(name) or types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
        return m
    out = types.SimpleNamespace(enable_custom_widget_manager=lambda: None)
    g = mod("google"); g.__path__ = []
    mod("google.colab", output=out)

    class _W:
        def __init__(self, *a, value=None, **k): self.value = value
    def interactive(fn, **kw):
        fn(**{k: v.value for k, v in kw.items()})
    widgets = types.SimpleNamespace(FloatSlider=_W)
    try:
        import ipywidgets  # noqa
    except ImportError:
        mod("ipywidgets", interactive=interactive, widgets=widgets, Layout=_W)


def clean(src):
    src = re.sub(r"^([ \t]*)[!%].*$", r"\1pass", src, flags=re.M)
    # IPython is not installed locally (and faking it in sys.modules confuses matplotlib)
    src = re.sub(r"^import IPython[ \t]*$", "pass", src, flags=re.M)
    return re.sub(r"^from IPython\.display import .*$", "display, HTML = print, str", src, flags=re.M)


def run(key):
    name, patch = JOBS[key]
    nb = json.load(open(os.path.join(HERE, name + ".ipynb")))
    cells = nb["cells"]
    srcs = {i: "".join(c["source"]) for i, c in enumerate(cells)}
    extra = patch(srcs) or {}
    new_cells = []
    for i, c in enumerate(cells):
        c["source"] = srcs[i]
        new_cells.append(c)
        if i in extra:
            new_cells.append({"cell_type": "code", "metadata": {}, "source": extra[i], "outputs": [], "execution_count": None})
    nb["cells"] = new_cells

    outdir = os.path.join(HERE, "outputs", name)
    os.makedirs(outdir, exist_ok=True)
    for f in os.listdir(outdir):
        os.remove(os.path.join(outdir, f))
    log = open(os.path.join(outdir, "log.txt"), "w")
    ns = {"__name__": "__main__"}
    nfig = 0
    count = 0
    for idx, c in enumerate(new_cells):
        if c["cell_type"] != "code":
            continue
        count += 1
        buf = io.StringIO()
        code = clean(c["source"])
        fn = f"<cell {idx}>"
        linecache.cache[fn] = (len(code), None, code.splitlines(True), fn)   # lets inspect.getsource work
        tree = ast.parse(code)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        err = None
        with contextlib.redirect_stdout(buf):
            try:
                exec(compile(tree, f"<cell {idx}>", "exec"), ns)
                if last is not None:
                    v = eval(compile(last, f"<cell {idx}>", "eval"), ns)
                    if v is not None:
                        print(repr(v))
            except Exception as e:  # noqa
                import traceback
                err = traceback.format_exc()
                print(err)
        text = buf.getvalue()
        outputs = []
        if text:
            outputs.append({"output_type": "stream", "name": "stdout", "text": text})
            log.write(f"\n----- cell {idx} -----\n{text}")
            sys.stdout.write(f"\n----- cell {idx} -----\n{text}")
        for num in plt.get_fignums():
            nfig += 1
            p = os.path.join(outdir, f"fig{nfig:02d}_cell{idx}.png")
            plt.figure(num).savefig(p, dpi=110, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(open(p, "rb").read()).decode(), "text/plain": "<Figure>"}})
        plt.close("all")
        c["outputs"], c["execution_count"] = outputs, count
        log.flush(); sys.stdout.flush()
        if err:
            break
    json.dump(nb, open(os.path.join(HERE, name + "_solved.ipynb"), "w"), indent=1)
    return err is None


if __name__ == "__main__":
    os.chdir(HERE)
    stub_modules()
    ok = all([run(k) for k in (sys.argv[1:] or list(JOBS))])
    sys.exit(0 if ok else 1)
