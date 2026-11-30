# Unified Forward and Backward Causal Inference for HVAC Soft-Fault Diagnosis

Reference implementation for the manuscript

> **Unified Forward and Backward Causal Inference via a Physics-Informed
> Structural Causal Model for Soft-Fault Diagnosis in Heterogeneous Tropical
> HVAC Installations** (*Advanced Engineering Informatics*).

A single script, `scm_hvac_inference.py`, reproduces every computational result
in the paper from a physics-informed Structural Causal Model (SCM):

- **Forward interventional inference** (do-operator) — the causal effect of
  filter cleaning across degradation stages (Section 4.2, **Table 5**, **Figure 4**).
- **Backward diagnostic inference** (Algorithm 1) — the posterior over the latent
  filter-cleanliness state under environmental ambiguity (Section 4.3, **Figure 5**).

The two directions operate over the **same** parameterized SCM: the stochastic
forward simulation is the likelihood engine inside the backward sampler, so the
two are two directions of one unified inferential engine.

---

## Requirements

- Python 3.12
- `numpy` 2.4.6, `scipy` 1.18.0, `pandas` 3.0.5, `matplotlib` 3.11.1
- `semopy` 2.3.11 — only needed to *re-estimate* the SCM parameters from raw data;
  the inference script itself uses the already-estimated coefficients (Table 3)
  and does not import semopy.

No GPU is required.

```bash
pip install numpy==2.4.6 scipy==1.18.0 pandas==3.0.5 matplotlib==3.11.1
```

## Usage

```bash
python3 scm_hvac_inference.py
```

This prints a full numerical summary and writes to the working directory:

| Output file | Paper artifact |
|---|---|
| `table5_interventional_effects.csv` | Table 5 (interventional causal effects) |
| `figure4_interventional.png`        | Figure 4 (interventional distributions) |
| `figure5_backward_posteriors.png`   | Figure 5 (backward-inference posteriors) |

Typical run time: **≈12 s** (backward) + **≈2 s** (forward) on a standard
multi-core CPU; peak memory is modest. All random seeds are fixed, so results
reproduce exactly.

## Using your own data

The SCM is defined by two blocks near the top of the script:

- **`MEANS` / `STDS`** — the *pooled* descriptive statistics of the sensor
  variables (manuscript Table 2), computed across all degradation stages.
  Replace these with your installation's pooled values.
- **`B`** — the standardized structural path coefficients (manuscript Table 3),
  obtained by fitting the SCM with `semopy` (maximum likelihood with Wishart).

Everything downstream (raw-scale coefficients, intercepts, residual standard
deviations) is derived from these two blocks, so no other edits are needed.

## How the code maps to Algorithm 1

Backward diagnostic inference is a **pseudo-marginal Metropolis–Hastings**
sampler: the likelihood is estimated by Monte-Carlo forward simulation and the
accepted estimate is retained with its state (retain-on-reject), so the chain's
stationary distribution is the exact target posterior.

| Function | Role (Algorithm 1 / Appendix A) |
|---|---|
| `scm_simulate`     | Structural equations (3)–(5); shared forward engine |
| `log_likelihood`   | Stochastic forward likelihood — marginalizes the exogenous terms U by averaging the per-simulation likelihoods across *M* draws (log-sum-exp) |
| `log_prior`        | Gaussian prior over V_clean |
| `map_to_category`  | Continuous-to-categorical posterior mapping (blockage % → degradation stage) |
| `run_chain`        | One chain: feasibility-constrained initialization, retain-on-reject, proposal adaptation |
| `run_backward`     | Four over-dispersed chains + convergence diagnostics |
| `split_rhat`, `multichain_ess` | Split-R̂ and bulk ESS |
| `do_operator_simulate`, `run_forward_trajectory` | Forward do-operator inference (Section 4.2) |

## Configuration

Key settings are grouped at the top of the script: MCMC sampler parameters
(`N_MCMC_SAMPLES`, `N_BURNIN`, `N_LIKELIHOOD`, `N_CHAINS`), the diagnostic query
(`EVIDENCE_CURRENT`, `EVIDENCE_VOUTT_B`), the Gaussian prior over V_clean
(`PRIOR_MEAN`, `PRIOR_STD`), and the degradation-stage interval definitions
(`STAGE_BOUNDS`). Figure typography is controlled by the `FONT_SCALE` and the
`matplotlib` rc-block near the top (set a serif family there for Times New Roman).

## Reproducibility note

The reported posteriors and interventional effects are produced deterministically
from fixed seeds. If you substitute your own `MEANS`/`STDS`/`B`, the numbers will
change accordingly; re-run the script and use its output as the single source of
truth for the corresponding tables and figures.

## Citation

Please cite the manuscript above if you use this code. A full citation will be
added upon acceptance.
