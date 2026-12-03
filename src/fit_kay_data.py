"""
Fit the continuum model's population parameters to raw trial-level pupil data
(e.g. Kay, Keogh, Andrillon & Pearson, 2022, eLife 11:e72484 source data).

Usage
  python fit_kay_data.py data.csv --participant pid --group group \
         --luminance lum --pupil pupil --vividness viv \
         --typical-label general --aphantasic-label aphantasia

The CSV must be trial-level, one row per imagery trial. Rename the arguments to match
the actual column names after you download the files (the eLife source-data files'
exact layout could not be checked from here). Luminance should code bright vs dark
(any two values; the brighter one is detected as the larger value or the label 'bright').

What it does
  1. Computes the empirical targets: group pupil-difference scores (dark minus bright),
     the mean within-person correlation of vividness with the imagery-congruent pupil
     response, and the between-person correlation of mean vividness with pupil difference.
  2. Approximate Bayesian computation (rejection): draws the typical group's mean
     misalignment, its spread across people, and the spread of report criteria;
     simulates the study with the same group sizes and trial counts; keeps the draws
     whose simulated statistics are closest to the empirical ones.
  3. Reports posterior summaries.

Limits
  Pupil and vividness data alone cannot tell H1, H3 and H5 apart (all three remove
  the pupil effect). They do constrain how much people vary in alignment versus report
  criterion, which yields the cross-decoding prediction in the proposal. Discriminating
  the hypotheses needs decoding data such as Chang et al. (2025).
"""
import argparse, numpy as np, pandas as pd
from continuum_model import Model, pearson, simulate_study


def empirical_targets(df, a):
    df = df.copy()
    lv = df[a.luminance]
    bright = (lv == lv.max()) if pd.api.types.is_numeric_dtype(lv) else lv.astype(str).str.lower().eq("bright")
    df["_congr"] = np.where(bright, -1, 1) * df[a.pupil]           # + = constriction to bright, dilation to dark
    out, per = {}, []
    for (pid, grp), d in df.groupby([a.participant, a.group]):
        per.append(dict(grp=grp, pdiff=2 * d["_congr"].mean(),
                        mviv=d[a.vividness].mean() if a.vividness else np.nan,
                        r=pearson(d[a.vividness].values.astype(float), d["_congr"].values)
                          if a.vividness and d[a.vividness].std() > 0 else np.nan))
    per = pd.DataFrame(per)
    typ, aph = per[per.grp == a.typical_label], per[per.grp == a.aphantasic_label]
    out["pdiff_typ"], out["pdiff_aph"] = typ.pdiff.mean(), aph.pdiff.mean()
    out["within_r"] = typ.r.mean()
    out["between_r"] = pearson(typ.mviv.values, typ.pdiff.values) if a.vividness else np.nan
    out["n_typ"], out["n_aph"] = len(typ), len(aph)
    out["trials"] = int(df.groupby(a.participant).size().median())
    return out


def abc(t, n_draws=1500, keep=0.05, seed=0):
    rng, m = np.random.default_rng(seed), Model(seed=1)
    # scale model pupil units to data units using the typical group's effect at the prior mean
    ref = simulate_study(m, rng, np.deg2rad(30), np.deg2rad(10), 0.2, t["n_typ"], t["n_aph"], t["trials"])
    scale = t["pdiff_typ"] / ref["pdiff_typ"]
    draws = []
    for _ in range(n_draws):
        mu, sd, cs = rng.uniform(0, 60), rng.uniform(1, 30), rng.uniform(0.02, 0.6)
        s = simulate_study(m, rng, np.deg2rad(mu), np.deg2rad(sd), cs, t["n_typ"], t["n_aph"], t["trials"])
        d = ((s["pdiff_aph"] * scale - t["pdiff_aph"]) / abs(t["pdiff_typ"])) ** 2 \
            + (s["within_r"] - t["within_r"]) ** 2 / 0.05 ** 2 \
            + (s["between_r"] - t["between_r"]) ** 2 / 0.15 ** 2
        draws.append((d, mu, sd, cs))
    draws.sort(key=lambda x: x[0]); acc = np.array(draws[: max(10, int(keep * n_draws))])[:, 1:]
    names = ["theta_mean_typical_deg", "theta_sd_typical_deg", "criterion_sd"]
    return {n: dict(mean=round(acc[:, i].mean(), 2), q05=round(np.quantile(acc[:, i], .05), 2),
                    q95=round(np.quantile(acc[:, i], .95), 2)) for i, n in enumerate(names)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv"); p.add_argument("--participant", default="participant")
    p.add_argument("--group", default="group"); p.add_argument("--luminance", default="luminance")
    p.add_argument("--pupil", default="pupil"); p.add_argument("--vividness", default="vividness")
    p.add_argument("--typical-label", default="general"); p.add_argument("--aphantasic-label", default="aphantasia")
    a = p.parse_args()
    t = empirical_targets(pd.read_csv(a.csv), a)
    print("Empirical targets:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()})
    post = abc(t)
    print("Posterior (ABC):")
    for k, v in post.items():
        print(f"  {k}: {v}")
    sd_ratio = post["theta_sd_typical_deg"]["mean"]
    print("\nPrediction: if theta_sd_typical is >= ~15 deg, an objective alignment measure "
          "(imagery->perception cross-decoding) should correlate with pupil-difference scores "
          "at r ~ 0.35-0.6 across typical imagers, even though vividness ratings do not.")
