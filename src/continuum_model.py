"""
Continuum version of the format-mismatch hypothesis (H5) + robustness + population fit.

Imagery:  x = g * W_theta z + noise,
          W_theta = cos(theta) * W  +  sin(theta) * F_mis W
theta = 0  -> imagery fully in the perceptual format (typical / hyperphantasic)
theta = 90 -> imagery fully in an orthogonal, non-perceptual format (aphantasia, H5)
The energy and information content of the imagined pattern are the same at every theta.

Parts
  A. theta sweep: every measure as a function of theta.
  B. Robustness: random nuisance parameters; how often does each hypothesis
     reproduce the observed aphantasic signature?
  C. Population model of Kay et al. (2022): 42 general-population participants and
     18 aphantasics, each with an alignment theta_i AND a report criterion c_i.
     Targets from the paper: (1) imagery pupil effect in the general population,
     none in aphantasia; (2) trial-by-trial vividness tracks the pupil response
     within people; (3) NO reliable between-person correlation of mean vividness
     with pupil-difference score among general-population participants.
"""
import numpy as np, json, os
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)


class Model:
    def __init__(self, D=64, K=8, sig_int=0.35, prior_w=3.0, seed=0):
        r = np.random.default_rng(seed)
        self.r, self.D, self.K, self.sig_int, self.prior_w = r, D, K, sig_int, prior_w
        Q, _ = np.linalg.qr(r.standard_normal((D, D)))
        self.Bp, Bc = Q[:, :K], Q[:, K:]
        self.lum = self.Bp[:, 0]
        coef = r.standard_normal((K, K)) * 0.6
        coef[:, 0] = np.where(np.arange(K) % 2 == 0, 1.5, -1.5)
        W = self.Bp @ coef.T
        self.W = W / np.linalg.norm(W, axis=0, keepdims=True)
        self.bright = np.arange(K) % 2 == 0
        R = np.linalg.qr(r.standard_normal((D - K, D - K)))[0][:, :K]
        self.Fmis = Bc @ R @ self.Bp.T

    # imagery patterns for object indices ks (vectorised), per-trial theta allowed
    def imagine(self, ks, g=1.0, theta=0.0, pi=1.0):
        ks = np.asarray(ks); th = np.broadcast_to(np.asarray(theta, float), ks.shape)
        Wk = self.W[:, ks]                                    # D x n
        sig = np.cos(th) * Wk + np.sin(th) * (self.Fmis @ Wk)
        x = g * sig + self.sig_int * self.r.standard_normal(Wk.shape)
        return x.T, pi                                        # n x D

    def measures(self, g=1.0, theta=0.0, pi=1.0, a=1.0, crit=1.3, n=600, sig_sens=0.6):
        r, K = self.r, self.K
        # rivalry priming
        k = r.integers(K, size=n); j = (k + 1 + r.integers(K - 1, size=n)) % K
        x, _ = self.imagine(k, g, theta); tr = pi * x
        dW = (self.W[:, k] - self.W[:, j]).T
        xin = 0.5 * (self.W[:, k] + self.W[:, j]).T + sig_sens * r.standard_normal((n, self.D))
        llr = (dW * xin).sum(1) / sig_sens**2 + self.prior_w * (dW * tr).sum(1)
        priming = np.mean(r.random(n) < 1 / (1 + np.exp(-llr))) - 0.5
        # pupil
        k = r.integers(K, size=n); x, _ = self.imagine(k, g, theta)
        pup = -(pi * x @ self.lum)
        pupil = pup[~self.bright[k]].mean() - pup[self.bright[k]].mean()
        # vividness
        s = a * pi * np.linalg.norm(x @ self.Bp, axis=1) / (self.sig_int * np.sqrt(K))
        viv = np.mean(1 + 4 / (1 + np.exp(-10 * (s - crit))))
        # decoding (raw activity)
        def samp(fn, m=25):
            ks = np.repeat(np.arange(K), m); return fn(ks), ks
        Xa, ya = samp(lambda ks: self.imagine(ks, g, theta)[0])
        Xb, yb = samp(lambda ks: self.imagine(ks, g, theta)[0])
        Xp, yp = samp(lambda ks: self.W[:, ks].T + 0.6 * r.standard_normal((len(ks), self.D)))
        def acc(Xt, yt, Xs, ys):
            C = np.array([Xt[yt == c].mean(0) for c in range(K)]); C /= np.linalg.norm(C, axis=1, keepdims=True)
            Xn = Xs / np.linalg.norm(Xs, axis=1, keepdims=True); return np.mean((Xn @ C.T).argmax(1) == ys)
        return dict(priming=priming, pupil=pupil, vividness=viv,
                    decode_within=acc(Xa, ya, Xb, yb), decode_cross=acc(Xp, yp, Xb, yb))


# ---------------- A. theta sweep -----------------------------------------------
def part_a():
    m = Model(seed=1)
    thetas = np.arange(0, 91, 10)
    res = {t: m.measures(theta=np.deg2rad(t)) for t in thetas}
    out = {k: [round(float(res[t][k]), 3) for t in thetas] for k in res[0]}
    out["theta_deg"] = thetas.tolist()
    return out


# ---------------- B. robustness ------------------------------------------------
SIGNATURE = lambda r, typ: (r["priming"] < 0.06 and abs(r["pupil"]) < 0.15 * typ["pupil"]
                           and r["vividness"] < 2.0 and r["decode_within"] > 0.35
                           and r["decode_cross"] < 0.25)

def part_b(n_draws=120, seed=11):
    rng = np.random.default_rng(seed)
    hyps = {
        "H1 weak generation": lambda u: dict(g=0.02 + 0.28 * u),
        "H2 access failure":  lambda u: dict(a=0.3 * u),
        "H3 low precision":   lambda u: dict(pi=0.05 + 0.25 * u),
        "H5 format mismatch": lambda u: dict(theta=np.deg2rad(85 + 5 * u)),
    }
    hits = {h: 0 for h in hyps}
    for d in range(n_draws):
        nuis = dict(D=int(rng.choice([32, 64, 128])), sig_int=rng.uniform(0.2, 0.5),
                    prior_w=rng.uniform(1, 5), seed=int(rng.integers(1e6)))
        m = Model(**nuis)
        typ = m.measures(n=300)
        for h, f in hyps.items():
            if SIGNATURE(m.measures(n=300, **f(rng.random())), typ):
                hits[h] += 1
    return {h: round(v / n_draws, 3) for h, v in hits.items()}


# ---------------- C. population fit to Kay et al. pattern ----------------------
def pearson(a, b):
    a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

def p_from_r(r, n):
    from math import erf, sqrt, atanh
    z = abs(atanh(r)) * sqrt(n - 3); return 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))

def simulate_study(m, rng, th_typ_mu, th_typ_sd, crit_sd, n_typ=42, n_aph=18, trials=48,
                   th_trial_sd=np.deg2rad(15), pupil_noise=1.0):
    groups = []
    for grp, n, mu, sd in [("typ", n_typ, th_typ_mu, th_typ_sd), ("aph", n_aph, np.deg2rad(85), np.deg2rad(4))]:
        for _ in range(n):
            th_i = np.clip(rng.normal(mu, sd), 0, np.pi / 2)
            c_i = rng.normal(1.3, crit_sd)
            ks = rng.integers(m.K, size=trials)
            th_t = np.clip(th_i + rng.normal(0, th_trial_sd, trials), 0, np.pi / 2)
            x, _ = m.imagine(ks, 1.0, th_t)
            lum_resp = x @ m.lum                                       # +: brighter imagery
            pupil = -lum_resp + pupil_noise * rng.standard_normal(trials)
            s = np.linalg.norm(x @ m.Bp, axis=1) / (m.sig_int * np.sqrt(m.K))
            viv = np.clip(np.round(1 + 3 / (1 + np.exp(-10 * (s - c_i)))), 1, 4)  # 1-4 scale
            sign = np.where(m.bright[ks], -1, 1)                        # expected pupil direction
            congruent = sign * pupil                                    # + = imagery-congruent response
            groups.append(dict(group=grp, viv=viv, congr=congruent, pdiff=congruent.mean() * 2,
                               mviv=viv.mean(), theta=th_i,
                               align_obj=np.cos(th_i) + 0.15 * rng.standard_normal()))  # noisy objective alignment (e.g. cross-decoding)
    typ = [g for g in groups if g["group"] == "typ"]; aph = [g for g in groups if g["group"] == "aph"]
    within = np.mean([pearson(g["viv"], g["congr"]) for g in typ if g["viv"].std() > 0])
    between = pearson(np.array([g["mviv"] for g in typ]), np.array([g["pdiff"] for g in typ]))
    return dict(pdiff_typ=np.mean([g["pdiff"] for g in typ]), pdiff_aph=np.mean([g["pdiff"] for g in aph]),
                viv_typ=np.mean([g["mviv"] for g in typ]), viv_aph=np.mean([g["mviv"] for g in aph]),
                within_r=within, between_r=between, between_p=p_from_r(between, len(typ)),
                objective_r=pearson(np.array([g["align_obj"] for g in typ]), np.array([g["pdiff"] for g in typ])))

def part_c(reps=60, seed=5):
    m = Model(seed=1); rng = np.random.default_rng(seed)
    grid = {"th_typ_sd": [5, 15, 25], "crit_sd": [0.05, 0.2, 0.4]}
    table = []
    for ts in grid["th_typ_sd"]:
        for cs in grid["crit_sd"]:
            runs = [simulate_study(m, rng, np.deg2rad(30), np.deg2rad(ts), cs) for _ in range(reps)]
            agg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            agg["frac_between_sig"] = float(np.mean([r["between_p"] < 0.05 and r["between_r"] > 0 for r in runs]))
            agg.update(th_typ_sd_deg=ts, crit_sd=cs)
            table.append({k: round(v, 3) if isinstance(v, float) else v for k, v in agg.items()})
    return table


if __name__ == "__main__":
    A = part_a(); print("A", json.dumps(A))
    B = part_b(); print("B", B)
    C = part_c(); [print("C", row) for row in C]
    json.dump(dict(theta_sweep=A, robustness=B, population=C), open(os.path.join(OUT, "continuum_results.json"), "w"), indent=1)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        th = A["theta_deg"]; typ_p = A["pupil"][0]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(th, np.array(A["priming"]) / A["priming"][0], "o-", label="Rivalry priming")
        ax.plot(th, np.array(A["pupil"]) / typ_p, "s-", label="Imagery pupil effect")
        ax.plot(th, (np.array(A["vividness"]) - 1) / (A["vividness"][0] - 1), "^-", label="Vividness above floor")
        ax.plot(th, (np.array(A["decode_cross"]) - .125) / (A["decode_cross"][0] - .125), "d-", label="Cross-decoding above chance")
        ax.plot(th, (np.array(A["decode_within"]) - .125) / (A["decode_within"][0] - .125), "x--", label="Within-imagery decoding above chance")
        ax.set_xlabel("Misalignment θ between imagery and perceptual format (degrees)")
        ax.set_ylabel("Proportion of typical (θ = 0) value"); ax.axhline(0, color="grey", lw=.8)
        ax.set_title("Everything but within-imagery decoding falls with misalignment"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "theta_sweep.png"), dpi=150)
    except ImportError:
        pass
