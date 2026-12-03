# aphantasia-model

A computational test of competing mechanisms for aphantasia, the absence of voluntary visual imagery.

Five candidate mechanisms are implemented as single parameter changes in one small generative model of vision, then compared against the known aphantasic signature: no imagery-driven binocular rivalry priming, no imagery-driven pupil response, low vividness reports, spared spatial memory, and imagery that is decodable from early visual cortex but does not cross-decode to perception ([Chang et al., 2025](https://doi.org/10.1016/j.cub.2024.12.012)).

**Main result:** only a *format mismatch* (H5) reproduces the full signature. Imagery content reaches early visual layers with its information intact, but in a code that perception, the pupil pathway and the introspective monitor do not read. A reanalysis of open data from [Kay et al. (2022)](https://doi.org/10.7554/eLife.72484) supports the model's continuum structure.

## The hypotheses

| | Mechanism | Model parameter |
|---|---|---|
| H1 | Weak top-down generation into early visual layers | gain `g` low |
| H2 | Imagery generated, but introspective access fails | access `a` = 0 |
| H3 | Imagery generated, but down-weighted as noise | precision `π` low |
| H4 | Same machinery, tasks routed through verbal/spatial strategies | not simulated |
| H5 | Imagery generated in a non-perceptual format | misalignment angle `θ` near 90° |

## Results

**Pilot simulation** (`src/aphantasia_model.py`). Only H5 matches every observed column:

| Regime | Priming | Pupil effect | Vividness (1–5) | Within-imagery decoding | Cross-decoding |
|---|---|---|---|---|---|
| Typical | 0.31 | 1.40 | 3.4 | 0.67 | 0.57 |
| H1 Weak generation | 0.06 | 0.12 | 1.6 | 0.13 | 0.16 |
| H2 Access failure | 0.32 | 1.36 | 1.0 | 0.70 | 0.63 |
| H3 Low precision | 0.09 | 0.20 | 1.0 | 0.71 | 0.57 |
| H5 Format mismatch | 0.00 | 0.02 | 1.5 | 0.66 | 0.15 |

Decoding chance is 0.125. Full table, including the memory-drawing measures, in `results/results_by_regime.csv`.

**Continuum model** (`src/continuum_model.py`). With misalignment as a continuous angle θ, priming, pupil effect, vividness and cross-decoding fall together while within-imagery decoding stays constant. Across 120 random nuisance-parameter settings, H5 at θ = 85–90° reproduced the full signature in 92% of draws; H1, H2 and H3 in 0%.

![Measures as a function of misalignment angle](results/theta_sweep.png)

**Reanalysis of Kay et al. (2022)** (`src/kay_analysis.py`). Among 42 typical imagers, rivalry priming and the imagery pupil response correlate at r = 0.62 (p < 0.001), while neither correlates with the *perceptual* pupil response. The 18 aphantasic participants fall on the same regression line. The model predicted an objective-measure correlation of r ≈ 0.35–0.6 despite vividness ratings not correlating between people.

![Rivalry priming against imagery pupil score](results/kay_priming_vs_pupil.png)

These data fit the continuum model but cannot by themselves separate H1, H3 and H5. The decisive test needs per-participant imagery-to-perception cross-decoding accuracies, such as those from Chang et al. (2025).

## Running it

Requires Python 3.9+.

```bash
pip install -r requirements.txt
python run_all.py              # everything (downloads the Kay et al. data first)
python run_all.py --no-data    # simulations only
python run_all.py --recovery   # also the parameter-recovery check for fit_kay_data.py
```

All outputs go to `results/`. Random seeds are fixed, so results reproduce exactly.

### Data

The Kay et al. (2022) source data are published by eLife under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) and are not redistributed here. `data/download_kay2022.py` fetches the four CSVs into `data/kay2022/` and checks them against SHA-256 hashes of the versions used for these results. If the download is blocked, get them by hand from the [article's figures page](https://elifesciences.org/articles/72484/figures) (Figure 1 source data 1–2, Figure 2 source data 1, Figure 3 source data 1), place them in `data/kay2022/`, and rerun the script to verify.

## Files

| File | What it does |
|---|---|
| `src/aphantasia_model.py` | Pilot: five regimes, eight simulated measures, priming-vs-ambiguity sweep |
| `src/continuum_model.py` | Graded misalignment θ, robustness sweep, simulated population studies |
| `src/kay_analysis.py` | Reanalysis of the Kay et al. (2022) participant-level data |
| `src/fit_kay_data.py` | Approximate Bayesian fit of population parameters to *trial-level* pupil data |
| `src/make_synthetic_data.py` | Synthetic trial-level data with known parameters, for testing the fit |
| `data/download_kay2022.py` | Downloads and verifies the Kay et al. source data |

## Limitations

The pilot model is deliberately linear and hand-parameterized, so it shows which mechanisms *can* produce the signature, not effect sizes. The spatial pathway is assumed rather than learned. Aphantasia is probably heterogeneous. The Kay et al. reanalysis uses participant-level summaries, so the trial-level fit (`fit_kay_data.py`) has only been validated on synthetic data.

## References

- Bainbridge, W. A., et al. (2021). Quantifying aphantasia through drawing. *Cortex*, 135, 159–172.
- Chang, S., Zhang, X., Cao, Y., Pearson, J., & Meng, M. (2025). Imageless imagery in aphantasia revealed by early visual cortex decoding. *Current Biology*. https://doi.org/10.1016/j.cub.2024.12.012
- Kay, L., Keogh, R., Andrillon, T., & Pearson, J. (2022). The pupillary light response as a physiological index of aphantasia, sensory and phenomenological imagery strength. *eLife*, 11, e72484. https://doi.org/10.7554/eLife.72484
- Keogh, R., & Pearson, J. (2018). The blind mind: No sensory visual imagery in aphantasia. *Cortex*, 105, 53–60.
- Zeman, A., Dewar, M., & Della Sala, S. (2015). Lives without imagery: Congenital aphantasia. *Cortex*, 73, 378–380.

## License

Code: MIT (see `LICENSE`). The Kay et al. data remain under their original CC-BY 4.0 license.
