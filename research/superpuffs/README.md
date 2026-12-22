# Are super-puffs ringed? HIP 41378 f and Kepler-51 b

This directory holds a Bayesian comparison of two explanations for two very-low-density planets. One is a puffy, ringless sphere. The other is a smaller planet with opaque rings. Light curves are computed with ExoRingPy.

| Target | Data | ln K (rings / sphere) | Ringed-mode planet radius |
|---|---|---|---|
| HIP 41378 f | K2 C5 + C18, 2 transits | −1.93 ± 0.33 | 4.3 R⊕ (80% of posterior) |
| Kepler-51 b | Kepler Q1–17, 29 transits | −1.80 ± 0.31 | 3.4 R⊕ (83% of posterior) |

For both planets the data mildly favour the sphere. The ringed solutions that restore normal densities need rocky rings reaching beyond the Roche limit. The two models differ mostly in short features at ingress and egress, which 30-minute exposures smear out. A single 1-minute-cadence transit with about 190 ppm per point (HIP 41378 f) or 300 ppm per point (Kepler-51 b) would separate them at 5σ.

## Reproduce

```bash
pip install "exoringpy[data,bayes]" corner
python research/superpuffs/prepare_data.py        # download, detrend and stack the light curves
python research/superpuffs/run_inference.py       # nested sampling + MCMC (hours; uses 15 processes)
python research/superpuffs/analyze.py             # evidence, densities, Roche limits, figures
python research/superpuffs/forecast.py            # photometric precision needed to decide
python research/superpuffs/make_rnaas_figure.py   # the summary figure
```

From a source checkout, set `PYTHONPATH=src` instead of installing.

The output files are:
- `results/`: nested-sampling and MCMC samples, `summary.json` and `forecast.json`
- `figures/`: all plots, including `rnaas_figure.pdf`
