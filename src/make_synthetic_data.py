"""
Generate a synthetic trial-level dataset with known parameters, for testing that
fit_kay_data.py recovers them (parameter-recovery check).

Ground truth: typical imagers have mean misalignment 30 deg, spread 15 deg,
report-criterion spread 0.30; aphantasics sit at 85 deg. Group sizes and trial
counts match Kay et al. (2022): 42 + 18 participants, 48 trials each.
"""
import os
import numpy as np
import pandas as pd
from continuum_model import Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "synthetic_test_data.csv")


def main(seed=42):
    m, rng, rows = Model(seed=1), np.random.default_rng(seed), []
    for grp, n, mu, sd in [("general", 42, 30, 15), ("aphantasia", 18, 85, 4)]:
        for i in range(n):
            th = np.clip(np.deg2rad(rng.normal(mu, sd)), 0, np.pi / 2)
            c = rng.normal(1.3, 0.3)
            ks = rng.integers(m.K, size=48)
            tt = np.clip(th + rng.normal(0, np.deg2rad(15), 48), 0, np.pi / 2)
            x, _ = m.imagine(ks, 1.0, tt)
            pupil = -(x @ m.lum) + rng.standard_normal(48)
            s = np.linalg.norm(x @ m.Bp, axis=1) / (m.sig_int * np.sqrt(m.K))
            viv = np.clip(np.round(1 + 3 / (1 + np.exp(-10 * (s - c)))), 1, 4)
            for k, pu, v in zip(ks, pupil, viv):
                rows.append(dict(participant=f"{grp}{i}", group=grp,
                                 luminance="bright" if m.bright[k] else "dark",
                                 pupil=pu, vividness=v))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
