"""
Test the continuum (format-alignment) model against Kay, Keogh, Andrillon & Pearson
(2022, eLife 11:e72484) participant-level source data.

Files (from the eLife figures page):
  fig1-data1: general population (n=42): imagery & perception pupil scores, rivalry priming (BR, %)
  fig1-data2: per-participant imagery pupil-difference score binned by vividness rating 1-4
  fig2-data1: BR and imagery pupil scores, controls and aphantasics
  fig3-data1: aphantasic group (n=18): imagery & perception pupil scores
Pupil-difference score = dark minus bright (positive = normal imagery light response).

Model logic: in the continuum model, imagery pupil effect P and rivalry priming B both scale
with each person's alignment A = cos(theta) (see theta_sweep.png); perception is untouched.
  P_i = k*A_i + e_P,   B_i - 50 = b*A_i + e_B,   aphantasia: A ~ 0
=> mean(P) = k*mean(A), mean(B) = b*mean(A), cov(P,B) = k*b*var(A)
=> squared coefficient of variation of alignment across typical imagers:
       CV^2 = var(A)/mean(A)^2 = cov(P,B) / (mean(P) * mean(B))
This needs no assumption about noise levels, only that the two measures' noises are independent.
"""
import numpy as np, pandas as pd, json, os, sys
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "kay2022")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
for _f in ["elife-72484-fig1-data1-v2.csv", "elife-72484-fig1-data2-v2.csv", "elife-72484-fig2-data1-v2.csv", "elife-72484-fig3-data1-v2.csv"]:
    if not os.path.exists(os.path.join(UP, _f)):
        sys.exit(f"Missing {_f} in {UP}. Run: python data/download_kay2022.py")
rd = lambda f: (lambda d: d.rename(columns=lambda c: c.strip()).dropna(how="all"))(pd.read_csv(os.path.join(UP, f)))
typ, aph = rd("elife-72484-fig1-data1-v2.csv"), rd("elife-72484-fig3-data1-v2.csv")
f2, viv = rd("elife-72484-fig2-data1-v2.csv"), pd.read_csv(os.path.join(UP, "elife-72484-fig1-data2-v2.csv"))
br_aph = f2["BR_aphan"].dropna().values
R = {}

def one(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; t = stats.ttest_1samp(x, 0)
    return dict(n=len(x), mean=round(x.mean(), 3), sd=round(x.std(ddof=1), 3), t=round(t.statistic, 2), p=round(t.pvalue, 5))

# 1. Group effects
R["group"] = {
    "typ_imagery_SS1": one(typ.Diff_SS1_imagery), "typ_imagery_SS4": one(typ.Diff_SS4_Imagery),
    "aph_imagery_SS1": one(aph.Diff_SS1_imagery), "aph_imagery_SS4": one(aph.Diff_SS4_Imagery),
    "typ_perception_SS1": one(typ.PDiff_SS1_imagery), "aph_perception_SS1": one(aph.PDiff_SS1_imagery),
    "typ_priming_minus50": one(typ.BR - 50), "aph_priming_minus50": one(br_aph - 50),
}
w = stats.ttest_ind(typ.PDiff_SS1_imagery, aph.PDiff_SS1_imagery, equal_var=False)
R["perception_typ_vs_aph"] = dict(t=round(w.statistic, 2), p=round(w.pvalue, 3))

# 2. Between-person correlations among typical imagers
def corr(x, y):
    r, p = stats.pearsonr(x, y); rs, ps = stats.spearmanr(x, y)
    return dict(r=round(r, 3), p=round(p, 3), rho=round(rs, 3), p_rho=round(ps, 3))
R["corr_typ"] = {
    "priming_vs_pupilSS1": corr(typ.BR, typ.Diff_SS1_imagery),
    "priming_vs_pupilSS4": corr(typ.BR, typ.Diff_SS4_Imagery),
    "pupilSS1_vs_pupilSS4": corr(typ.Diff_SS1_imagery, typ.Diff_SS4_Imagery),
    "perception_vs_imagery_pupilSS1": corr(typ.PDiff_SS1_imagery, typ.Diff_SS1_imagery),
    "perception_vs_priming": corr(typ.PDiff_SS1_imagery, typ.BR),
}

# 3. Within-person: pupil score as a function of vividness rating
def slopes(cols):
    out = []
    for _, row in viv[cols].iterrows():
        y = row.values.astype(float); x = np.arange(1, 5); m = ~np.isnan(y)
        if m.sum() >= 2 and np.ptp(x[m]) > 0:
            out.append(np.polyfit(x[m], y[m], 1)[0])
    return np.array(out)
s1, s4 = slopes(["Viv1", "Viv2", "Viv3", "Viv4"]), slopes(["Viv1.1", "Viv2.1", "Viv3.1", "Viv4.1"])
R["within_vividness_slope"] = {"SS1": one(s1), "SS4": one(s4), "combined": one(np.r_[s1, s4])}
R["pupil_by_vividness_bin_SS1"] = [round(float(viv[c].mean()), 3) for c in ["Viv1", "Viv2", "Viv3", "Viv4"]]
R["pupil_by_vividness_bin_SS4"] = [round(float(viv[c].mean()), 3) for c in ["Viv1.1", "Viv2.1", "Viv3.1", "Viv4.1"]]

# 4. Latent alignment spread (CV) with bootstrap, baseline = aphantasic group means (A ~ 0)
P0, B0 = np.nanmean(aph.Diff_SS1_imagery), np.mean(br_aph) - 50
def cv2(P, B):
    P = P - P0; B = B - 50 - B0
    return np.cov(P, B)[0, 1] / (P.mean() * B.mean())
P, B = typ.Diff_SS1_imagery.values, typ.BR.values
est = cv2(P, B); rng = np.random.default_rng(0); boot = []
for _ in range(10000):
    i = rng.integers(len(P), size=len(P)); boot.append(cv2(P[i], B[i]))
boot = np.array(boot)
cv = np.sqrt(max(est, 0)); q = np.quantile(boot, [0.05, 0.95])
R["alignment_CV"] = dict(cv2=round(est, 3), cv=round(cv, 3), cv2_q05=round(q[0], 3), cv2_q95=round(q[1], 3),
                         cv_q95=round(float(np.sqrt(max(q[1], 0))), 3),
                         frac_boot_cv2_le_0=round(float(np.mean(boot <= 0)), 3))
# theta spread implied (delta method: sd(theta) ~ CV * cot(mean theta)), for illustrative mean thetas
R["theta_sd_deg_implied"] = {f"mean_theta_{m}deg": dict(point=round(np.degrees(cv / np.tan(np.radians(m))), 1),
                             upper90=round(np.degrees(R['alignment_CV']['cv_q95'] / np.tan(np.radians(m))), 1))
                             for m in (20, 30, 45)}

json.dump(R, open(os.path.join(OUT, "kay_analysis_results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))

# 5. Do aphantasics fall on the typical imagers' line? (one continuum vs. separate group)
Pa = aph.Diff_SS1_imagery.values[: len(br_aph)]
slope, icpt, *_ = stats.linregress(P, B)
resid_typ = B - (icpt + slope * P); resid_aph = br_aph - (icpt + slope * Pa)
tt = stats.ttest_ind(resid_aph, resid_typ, equal_var=False)
R["aph_on_typical_line"] = dict(slope=round(slope, 2), intercept=round(icpt, 2),
                               mean_resid_aph=round(resid_aph.mean(), 2), t=round(tt.statistic, 2), p=round(tt.pvalue, 3),
                               typ_below_aph_mean_pupil=int(np.sum(P <= Pa.mean())),
                               typ_with_priming_le_aph_mean=int(np.sum(B <= br_aph.mean())))
json.dump(R, open(os.path.join(OUT, "kay_analysis_results.json"), "w"), indent=1)
print(json.dumps(R["aph_on_typical_line"]))

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(P, B, s=28, label=f"General population (n={len(P)})", color="#2b6cb0")
    ax.scatter(Pa, br_aph, s=34, marker="s", label=f"Aphantasia (n={len(Pa)})", color="#c05621")
    xs = np.linspace(min(P.min(), Pa.min()), P.max(), 50); ax.plot(xs, icpt + slope * xs, color="#2b6cb0", lw=1.2)
    ax.axhline(50, color="grey", lw=.8, ls=":"); ax.axvline(0, color="grey", lw=.8, ls=":")
    ax.set_xlabel("Imagery pupil score, set size 1 (dark − bright)"); ax.set_ylabel("Binocular rivalry priming (%)")
    r = R["corr_typ"]["priming_vs_pupilSS1"]["r"]
    ax.set_title(f"Two sensory imagery measures agree across people (r = {r:.2f})")
    ax.legend(fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "kay_priming_vs_pupil.png"), dpi=150)
except ImportError:
    pass
