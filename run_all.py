"""
Reproduce every result in the repository.

  python run_all.py            # simulations + Kay et al. reanalysis
  python run_all.py --no-data  # simulations only (no download needed)
  python run_all.py --recovery # also run the slow parameter-recovery check (~minutes)

Outputs are written to results/.
"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(*args):
    print(f"\n=== {' '.join(args)}")
    subprocess.run([PY, *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    run("src/aphantasia_model.py")
    run("src/continuum_model.py")
    if "--no-data" not in sys.argv:
        run("data/download_kay2022.py")
        run("src/kay_analysis.py")
    if "--recovery" in sys.argv:
        run("src/make_synthetic_data.py")
        run("src/fit_kay_data.py", "results/synthetic_test_data.csv")
    print("\nDone. See results/.")
