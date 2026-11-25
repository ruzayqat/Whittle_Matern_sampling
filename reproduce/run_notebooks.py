#!/usr/bin/env python3
"""Run the reproduction notebooks without opening JupyterLab.

    python reproduce/run_notebooks.py                 # all notebooks NN_*.ipynb, in order
    python reproduce/run_notebooks.py 02 04           # notebooks whose names start with 02 or 04
    python reproduce/run_notebooks.py --inplace 03    # execute with nbclient and save the outputs

Without --inplace, the code cells of each notebook run in order in one namespace, with the working
directory reproduce/ and the Agg backend; nothing is written into the notebooks, and neither Jupyter nor
IPython is needed (numpy, scipy, matplotlib and xarray are). Markdown cells, including the documented
recompute commands, are never executed. The exit status is the number of failed notebooks.
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def run_plain(nb_path):
    with open(nb_path) as f:
        nb = json.load(f)
    os.chdir(HERE)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import matplotlib
    matplotlib.use("Agg")
    ns = {"__name__": "__main__"}
    n_ok = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if not src.strip():
            continue
        t0 = time.time()
        try:
            exec(compile(src, f"{os.path.basename(nb_path)}[cell {i}]", "exec"), ns)
            n_ok += 1
            print(f"  [cell {i:2d}] ok ({time.time() - t0:.1f} s)", flush=True)
        except Exception:
            print(f"  [cell {i:2d}] FAILED ({time.time() - t0:.1f} s)", flush=True)
            traceback.print_exc()
            return False
        finally:
            import matplotlib.pyplot as plt
            plt.close("all")
    print(f"  {n_ok} code cells ran")
    return True


def run_nbclient(nb_path):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(nb_path, as_version=4)
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
    nbformat.write(nb, nb_path)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="*", help="run only notebooks whose names start with these prefixes")
    ap.add_argument("--inplace", action="store_true", help="execute with nbclient and save the outputs")
    a = ap.parse_args()
    nbs = sorted(glob.glob(os.path.join(HERE, "[0-9][0-9]_*.ipynb")))
    if a.prefixes:
        nbs = [n for n in nbs if any(os.path.basename(n).startswith(p) for p in a.prefixes)]
    failed = []
    for nb in nbs:
        print(f"=== {os.path.basename(nb)}", flush=True)
        t0 = time.time()
        try:
            ok = run_nbclient(nb) if a.inplace else run_plain(nb)
        except Exception:
            traceback.print_exc()
            ok = False
        print(f"=== {os.path.basename(nb)}: {'ok' if ok else 'FAILED'} ({time.time() - t0:.0f} s)\n", flush=True)
        if not ok:
            failed.append(os.path.basename(nb))
    print("failed:", failed if failed else "none")
    sys.exit(len(failed))


if __name__ == "__main__":
    main()
