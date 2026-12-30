"""Effect of the da.py root fix (issue #8) on the longest series (F39).

Until December 2026 analyse_one dropped every zero of Q_K within 1e-8 of the
selected one, so ensemble's defect filter could miss a close pair. For every
approximant of the unbiased ensembles (K = 2, 3; L = 0-10; the last 11 values
of M) this applies the filter with and without that cutoff, and prints how many
decisions differ and the smallest distance from x_c to another zero of Q_K.

Usage: python defect_audit.py bond|site|wall [--workers 18]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")  # before numpy: one thread per worker

sys.path.insert(0, str(Path(__file__).resolve().parent))
import da  # noqa: E402
import nonphys  # noqa: E402
import wall_analysis  # noqa: E402
from series_input import load_record  # noqa: E402

SERIES = Path(__file__).resolve().parents[1] / "results/series"
# file, key, terms, guess for x_c, series names
SETS = {"bond": ("bond220.json", "bond_220", 220, 0.6447, ("S", "mu01", "mu02", "mu20", "R1", "R2")),
        "site": ("site190.json", "site_190", 190, 0.70549, ("S", "mu01", "mu02", "mu20", "R1", "R2")),
        "wall": ("wall130.json", "bond_wall_130", 130, 0.6447, ("T", "S", "Rt", "Rx"))}


def defective(xc, others, radius=0.002):
    """The rejection rule of da.ensemble."""
    return any(abs(r - xc) < radius or (abs(r.imag) < 1e-6 and xc - 0.05 < r.real < xc)
               for r in others)


def job(task):
    which, name, K, back = task
    fname, key, T, guess, _ = SETS[which]
    build = wall_analysis.all_series if which == "wall" else nonphys.all_series
    s = build(load_record(str(SERIES / fname), key), T)[name]
    theta = da._theta_powers(s, K)
    out = []
    for L in range(0, 11, 2):
        for degs in da.degree_sets(len(s) - back, K, L):
            e = da.analyse_one(s, K, L, degs, guess, theta)
            if e is not None:
                old = [r for r in e.others if abs(r - e.xc) > 1e-8]
                out.append((min((abs(r - e.xc) for r in e.others), default=float("inf")),
                            defective(e.xc, e.others), defective(e.xc, old)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=list(SETS))
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    tasks = [(a.which, n, K, b) for K in (3, 2) for n in SETS[a.which][4] for b in range(11)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(job, tasks) for r in part]
    print(f"{a.which}: fits {len(rows)}, kept {sum(not r[1] for r in rows)}, "
          f"decisions changed {sum(r[1] != r[2] for r in rows)}, "
          f"smallest distance {min(r[0] for r in rows):.3g}")


if __name__ == "__main__":
    main()
