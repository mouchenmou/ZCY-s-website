"""Run a notebook's code cells as one plain Python script (no Jupyter needed).

usage: python3 run_nb.py <notebook.ipynb> <output_dir>

Shell (`!`) and magic (`%`) lines are dropped, every figure is saved as a PNG
into <output_dir>, and stdout goes to the terminal.
"""
import json
import os
import runpy
import sys
from pathlib import Path

nb_path, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
nb = json.loads(nb_path.read_text(encoding="utf-8"))

HEADER = f'''\
import matplotlib as _mpl
_mpl.use("Agg")
import matplotlib.pyplot as _plt
_FIG_COUNT = [0]
_CELL = [0]
def _save_figs(*args, **kwargs):
    for num in _plt.get_fignums():
        fig = _plt.figure(num)
        _FIG_COUNT[0] += 1
        path = r"{out_dir}" + f"/cell{{_CELL[0]:02d}}_fig{{_FIG_COUNT[0]:02d}}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        print(f"[figure saved] {{path}}")
    _plt.close("all")
_plt.show = _save_figs
'''

parts = [HEADER]
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    lines = "".join(cell["source"]).splitlines()
    lines = [("pass  # " + l.strip()) if l.lstrip().startswith(("!", "%")) else l for l in lines]
    parts.append(f"\n# ===== cell {i} =====\n_CELL[0] = {i}\nprint('\\n===== cell {i} =====', flush=True)\n")
    parts.append("\n".join(lines))
    parts.append("\n_save_figs()\n")

script = out_dir / (nb_path.stem + "_script.py")
script.write_text("\n".join(parts), encoding="utf-8")
os.chdir(out_dir)
runpy.run_path(str(script), run_name="__main__")
