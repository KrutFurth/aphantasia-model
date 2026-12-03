"""
Pilot simulation: competing mechanisms of aphantasia in one generative model.

Architecture (deliberately minimal and fully linear-Gaussian, so every effect is traceable):
  - High level: object identity z (one of K objects) plus a spatial location.
  - Early visual layer x (D dims). Perception: x = W z + sensory noise.
    W's columns span the "perceptual subspace" (the format perception uses).
    Dimension 0 of the perceptual code carries luminance (drives the pupil).
  - Imagery: top-down generation with no input:
        x_img = g * F(W z) + internal noise
    g  = top-down gain
    F  = format map (identity normally; a rotation out of the perceptual subspace in H5)
  - Inference / downstream use of imagery is weighted by precision pi.
  - Metacognitive monitor: reads how perception-like the (precision-weighted) imagery
    trace is, through an access gate a, and outputs a vividness report on 1-5.
  - Dorsal/spatial pathway: separate location code, untouched by all hypotheses.

Regimes:
  Typical            g=1,   F=I,        pi=1,    a=1
  H1 weak generation g=0.1, F=I,        pi=1,    a=1
  H2 access failure  g=1,   F=I,        pi=1,    a=0
  H3 low precision   g=1,   F=I,        pi=0.15, a=1
  H5 format mismatch g=1,   F=rotation, pi=1,    a=1
(H4, a pure strategy difference, is not a parameter of this model and is not simulated.)

Simulated measures:
  1. Binocular rivalry priming   6. Within-imagery decoding (V1 analogue)
  2. Imagery pupil response      7. Imagery -> perception cross-decoding
  3. Vividness report            8. Drawing from memory: objects recalled,
  4. Priming vs ambiguity sweep     false objects, spatial error
"""

import numpy as np
import csv, json, os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)

D, K = 64, 8                  # early-layer dims, number of objects
SIG_INT = 0.35                # internal noise during imagery
SIG_SENS = 0.6                # default sensory noise in rivalry
N_TRIALS = 400

# --- Perceptual code -------------------------------------------------------
# Orthonormal basis for the perceptual subspace; object prototypes live in it.
Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
B_perc = Q[:, :K]             # perceptual subspace (D x K)
B_comp = Q[:, K:]             # its complement (unused by perception)
lum_axis = B_perc[:, 0]       # luminance direction (drives pupil)

coef = rng.standard_normal((K, K)) * 0.6
coef[:, 0] = np.where(np.arange(K) % 2 == 0, 1.5, -1.5)   # even = bright, odd = dark
W = B_perc @ coef.T           # columns = object prototypes (D x K)
W /= np.linalg.norm(W, axis=0, keepdims=True)
bright = (np.arange(K) % 2 == 0)

# H5 format map: same content, rotated into the complement subspace.
R = np.linalg.qr(rng.standard_normal((D - K, D - K)))[0][:, :K]
F_mismatch = B_comp @ R @ B_perc.T      # maps perceptual subspace -> complement

REGIMES = {
    "Typical":            dict(g=1.0, F=np.eye(D), pi=1.0,  a=1.0),
    "H1 weak generation": dict(g=0.1, F=np.eye(D), pi=1.0,  a=1.0),
    "H2 access failure":  dict(g=1.0, F=np.eye(D), pi=1.0,  a=0.0),
    "H3 low precision":   dict(g=1.0, F=np.eye(D), pi=0.15, a=1.0),
    "H5 format mismatch": dict(g=1.0, F=F_mismatch, pi=1.0, a=1.0),
}


def imagine(p, k):
    """Top-down generation of object k into the early layer."""
    return p["g"] * p["F"] @ W[:, k] + SIG_INT * rng.standard_normal(D)


def perceptual_strength(p, x):
    """Precision-weighted amount of imagery that is in perceptual format."""
    return p["pi"] * np.linalg.norm(B_perc.T @ x)


# --- 1 & 4. Rivalry priming --------------------------------------------------
def rivalry_priming(p, sig_sens=SIG_SENS, n=N_TRIALS):
    """Imagine k, then view an ambiguous k/j mixture. Residual imagery acts as a
    prior. Returns P(imagined percept dominates) - 0.5."""
    wins = 0
    for _ in range(n):
        k, j = rng.choice(K, 2, replace=False)
        trace = p["pi"] * imagine(p, k)                      # residual, precision-weighted
        x_in = 0.5 * (W[:, k] + W[:, j]) + sig_sens * rng.standard_normal(D)
        # log-likelihood ratio from input + prior from trace (projected via perceptual code)
        llr = (W[:, k] - W[:, j]) @ x_in / sig_sens**2 + 3.0 * (W[:, k] - W[:, j]) @ trace
        wins += rng.random() < 1 / (1 + np.exp(-llr))
    return wins / n - 0.5


# --- 2. Pupil ----------------------------------------------------------------
def pupil_effect(p, n=N_TRIALS):
    """Pupil size = -luminance of precision-weighted early activity.
    Returns dark-minus-bright pupil difference (positive = normal effect)."""
    vals = {True: [], False: []}
    for _ in range(n):
        k = rng.integers(K)
        x = p["pi"] * imagine(p, k)
        vals[bright[k]].append(-(lum_axis @ x))
    return np.mean(vals[False]) - np.mean(vals[True])


# --- 3. Vividness report -----------------------------------------------------
def vividness(p, n=N_TRIALS):
    """Monitor: is there perception-like activity? Gated by access a. Maps to 1-5."""
    out = []
    for _ in range(n):
        k = rng.integers(K)
        s = p["a"] * perceptual_strength(p, imagine(p, k))
        noise_floor = SIG_INT * np.sqrt(K)                    # expected norm of pure noise
        conf = 1 / (1 + np.exp(-10 * (s / noise_floor - 1.3)))  # threshold above noise
        out.append(1 + 4 * conf)
    return float(np.mean(out))


# --- 6 & 7. Decoding ---------------------------------------------------------
def decoding(p, n_per=30):
    """Nearest-centroid decoders on 'V1' activity (raw early layer, no precision
    weighting: fMRI sees the activity whether or not downstream uses it)."""
    def sample(fn):
        X, y = [], []
        for k in range(K):
            for _ in range(n_per):
                X.append(fn(k)); y.append(k)
        return np.array(X), np.array(y)

    Xi_tr, yi_tr = sample(lambda k: imagine(p, k))
    Xi_te, yi_te = sample(lambda k: imagine(p, k))
    Xp_tr, yp_tr = sample(lambda k: W[:, k] + SIG_SENS * rng.standard_normal(D))

    def acc(Xtr, ytr, Xte, yte):
        C = np.array([Xtr[ytr == k].mean(0) for k in range(K)])
        C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
        Xn = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-9)
        return float(np.mean(np.argmax(Xn @ C.T, 1) == yte))

    return acc(Xi_tr, yi_tr, Xi_te, yi_te), acc(Xp_tr, yp_tr, Xi_te, yi_te)


# --- 8. Drawing from memory --------------------------------------------------
def drawing(p, n_scenes=200, n_obj=6, n_schema=4):
    """Each scene has n_obj objects at locations. Recall per object combines a
    verbal/semantic route (fixed) with visual reconstruction (needs perceptual-format
    imagery). Visual reconstruction also fills in schema-typical objects that were
    not there (false memories). Location recall uses the separate spatial pathway."""
    rec, false, sp_err = [], [], []
    verbal = 0.55
    for _ in range(n_scenes):
        recalled, q_scene = 0, []
        for _ in range(n_obj):
            k = rng.integers(K)
            x = imagine(p, k)
            # quality of perceptual-format reconstruction of object k (≈1 typical)
            q = p["pi"] * max(0.0, (B_perc.T @ x) @ (B_perc.T @ W[:, k]))
            q_scene.append(min(1.0, q))
            visual = 1 / (1 + np.exp(-6 * (q - 0.5)))
            recalled += rng.random() < verbal + (1 - verbal) * visual
        rec.append(recalled)
        # false memories: schema-driven top-down filling, proportional to perceptual-format strength
        false.append(rng.binomial(n_schema, 0.25 * np.mean(q_scene)))
        sp_err.append(np.abs(rng.normal(0, 0.08)))          # dorsal pathway: identical in all regimes
    return float(np.mean(rec)), float(np.mean(false)), float(np.mean(sp_err))


# --- Run ---------------------------------------------------------------------
def main():
    rows = []
    for name, p in REGIMES.items():
        dec_within, dec_cross = decoding(p)
        rec, fal, sp = drawing(p)
        rows.append(dict(
            regime=name,
            priming=round(float(rivalry_priming(p)), 3),
            pupil_dark_minus_bright=round(float(pupil_effect(p)), 3),
            vividness_1to5=round(vividness(p), 2),
            decode_within_imagery=round(dec_within, 2),
            decode_cross_perception=round(dec_cross, 2),
            objects_recalled_of6=round(rec, 2),
            false_objects=round(fal, 2),
            spatial_error=round(sp, 3),
        ))
        print(rows[-1])

    with open(os.path.join(OUT, "results_by_regime.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    # Novel prediction: priming as a function of sensory ambiguity (noise in the rivalry input).
    sigs = [0.3, 0.6, 1.0, 2.0, 4.0, 8.0]
    sweep = {name: [round(float(rivalry_priming(p, s, n=3000)), 3) for s in sigs]
             for name, p in REGIMES.items()}
    with open(os.path.join(OUT, "priming_vs_ambiguity.json"), "w") as f:
        json.dump({"sensory_noise": sigs, "priming": sweep}, f, indent=1)
    print(json.dumps(sweep, indent=1))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for name, ys in sweep.items():
            ax.plot(sigs, ys, marker="o", label=name)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("Sensory noise in rivalry display (higher = more ambiguous)")
        ax.set_ylabel("Priming: P(imagined wins) − 0.5")
        ax.set_title("Imagery priming vs. display ambiguity")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(OUT, "priming_vs_ambiguity.png"), dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
