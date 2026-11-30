"""
================================================================================
Unified Forward and Backward Causal Inference via a Physics-Informed
Structural Causal Model for Soft-Fault Diagnosis in Tropical HVAC Installations
--------------------------------------------------------------------------------
Manuscript: Sahoh et al. 'Unified forward and backward causal inference via a Physics-Informed structural causal model
for soft fault diagnosis in heterogeneous tropical HVAC installations'. Advanced Engineering Informatics.

Single-file reproduction of all computational results:
  * Forward interventional inference (do-operator)  -> Table 5, Figure 4
  * Backward diagnostic inference (Algorithm 1)      -> Section 4.3, Figure 5

Run:
    python3 scm_hvac_inference.py

Outputs (written to the working directory):
    table5_interventional_effects.csv   degradation trajectory (Table 5)
    figure4_interventional.png          interventional distributions (Figure 4)
    figure5_backward_posteriors.png     backward posteriors + traces (Figure 5)
    console summary                     all reported numbers

Algorithm 1 (backward diagnostic inference) is a pseudo-marginal
Metropolis-Hastings sampler: the likelihood is estimated by Monte-Carlo forward
simulation and the accepted estimate is retained with its state (retain-on-reject),
so the stationary distribution is the exact target posterior. Convergence is
assessed over four over-dispersed chains via split-R-hat and bulk ESS.

DATA CONSTANTS: the MEANS and STDS below are the POOLED descriptive statistics
of the sensor variables (Table 2), computed across all degradation stages.
Replace them with your authoritative pooled values to reproduce your dataset
exactly; the standardized path coefficients come from Table 3.
================================================================================
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# FONTS  (uniform, enlarged typography for all figures; Reviewer 2, Q3)
# Set FONT_FAMILY = "serif" and FONT_SERIF = ["Times New Roman", ...] for Times.
# ============================================================================
FONT_SCALE = 1.0
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        13 * FONT_SCALE,
    "axes.titlesize":   15 * FONT_SCALE,
    "axes.labelsize":   14 * FONT_SCALE,
    "xtick.labelsize":  12 * FONT_SCALE,
    "ytick.labelsize":  12 * FONT_SCALE,
    "legend.fontsize":  12 * FONT_SCALE,
    "figure.titlesize": 16 * FONT_SCALE,
    "axes.linewidth":   1.0,
})

# ============================================================================
# 0. CONFIGURATION
# ============================================================================
BASE_SEED = 42

# -- Backward inference (MCMC) --
N_MCMC_SAMPLES = 8000     # retained draws per chain (post burn-in)
N_BURNIN       = 2000     # burn-in iterations (N_total = 10,000)
N_LIKELIHOOD   = 200      # Monte-Carlo draws (M) per likelihood evaluation
N_CHAINS       = 4        # over-dispersed chains
PROPOSAL_STD   = 30.0     # initial random-walk scale (adapted during burn-in)
TARGET_RATE    = 0.30     # target acceptance rate for adaptation
ADAPT_INTERVAL = 200
VOUTT_SUPPORT  = (20.0, 38.0)       # support of the inferred outdoor temperature
PRIOR_MEAN, PRIOR_STD = 35.0, 25.0  # Gaussian prior over V_clean (blockage %)

# -- Diagnostic query (Section 4.3) --
EVIDENCE_CURRENT = 5.0    # observed "high current" (A)
EVIDENCE_VOUTT_B = 25.0   # Case B: confirmed cool outdoor temperature (deg C)

# -- Forward inference (Section 4.2) --
N_FORWARD = 5000          # Monte-Carlo samples per interventional distribution

# -- Degradation stages --
STAGE_ORDER  = ["Normal", "Incipient", "Early-warning", "Critical"]
STAGE_BLOCKAGE = {"Normal": 0, "Incipient": 30, "Early-warning": 50, "Critical": 70}
STAGE_BOUNDS = {"Normal": (0, 15), "Incipient": (15, 35),
                "Early-warning": (35, 70), "Critical": (70, 100)}
STAGE_COLORS = {"Normal": "#2196F3", "Incipient": "#4CAF50",
                "Early-warning": "#FF9800", "Critical": "#F44336"}

# ============================================================================
# 1. PHYSICS-INFORMED SCM  (Table 2 pooled statistics + Table 3 coefficients)
#    EDIT MEANS / STDS for your data.
# ============================================================================
MEANS = {"outdoor_temp": 27.428, "ac_cleanliness": 34.091,
         "ac1_current": 2.0625, "ac1_wind_speed": 1.1875, "indoor_temp": 25.215}
STDS  = {"outdoor_temp": 2.354, "ac_cleanliness": 25.820,
         "ac1_current": 2.530, "ac1_wind_speed": 1.095, "indoor_temp": 1.165}

# Standardized path coefficients (Std. beta), Table 3
B = {"current_outT": 0.277, "current_clean": 0.633,
     "wind_current": 0.434, "wind_clean": -0.031,
     "inT_outT": 0.084, "inT_current": -0.136, "inT_wind": -0.484}

# Raw-scale coefficients: raw = std_beta * (SD_child / SD_parent)
COEFF = {
    "current_outT":  B["current_outT"]  * (STDS["ac1_current"]    / STDS["outdoor_temp"]),
    "current_clean": B["current_clean"] * (STDS["ac1_current"]    / STDS["ac_cleanliness"]),
    "wind_current":  B["wind_current"]  * (STDS["ac1_wind_speed"] / STDS["ac1_current"]),
    "wind_clean":    B["wind_clean"]    * (STDS["ac1_wind_speed"] / STDS["ac_cleanliness"]),
    "inT_outT":      B["inT_outT"]      * (STDS["indoor_temp"]    / STDS["outdoor_temp"]),
    "inT_current":   B["inT_current"]   * (STDS["indoor_temp"]    / STDS["ac1_current"]),
    "inT_wind":      B["inT_wind"]      * (STDS["indoor_temp"]    / STDS["ac1_wind_speed"]),
}
# Residual SDs: SD_child * sqrt(1 - sum of squared std.beta for that equation)
RESIDUALS = {
    "ac1_current":    max(abs(STDS["ac1_current"]    * np.sqrt(max(1 - B["current_outT"]**2 - B["current_clean"]**2, 0))), 0.01),
    "ac1_wind_speed": max(abs(STDS["ac1_wind_speed"] * np.sqrt(max(1 - B["wind_current"]**2 - B["wind_clean"]**2, 0))), 0.01),
    "indoor_temp":    max(abs(STDS["indoor_temp"]    * np.sqrt(max(1 - B["inT_outT"]**2 - B["inT_current"]**2 - B["inT_wind"]**2, 0))), 0.01),
}
# Structural-equation intercepts: E[Y] - sum(coeff * E[parent])
_INT_CURR = (MEANS["ac1_current"] - COEFF["current_outT"]*MEANS["outdoor_temp"]
             - COEFF["current_clean"]*MEANS["ac_cleanliness"])
_INT_WIND = (MEANS["ac1_wind_speed"] - COEFF["wind_current"]*MEANS["ac1_current"]
             - COEFF["wind_clean"]*MEANS["ac_cleanliness"])
_INT_INT  = (MEANS["indoor_temp"] - COEFF["inT_outT"]*MEANS["outdoor_temp"]
             - COEFF["inT_current"]*MEANS["ac1_current"] - COEFF["inT_wind"]*MEANS["ac1_wind_speed"])


# ============================================================================
# 2. CORE STRUCTURAL SIMULATION  (Equations 3-5; shared by both directions)
#    Folded normal (abs) enforces physical non-negativity of current and wind.
# ============================================================================
def scm_simulate(v_outT, v_clean, rng, n):
    """Draw n samples of (current, wind, inT) under do(V_clean = v_clean).

    v_outT may be a scalar (held) or an array of length n (sampled).  The signed
    structural values propagate through the equations; physical non-negativity of
    current and wind is enforced by folding (abs) only on the returned outputs,
    so the SAME engine serves both the forward and backward directions."""
    eps_curr = rng.normal(0, RESIDUALS["ac1_current"],    n)
    eps_wind = rng.normal(0, RESIDUALS["ac1_wind_speed"], n)
    eps_inT  = rng.normal(0, RESIDUALS["indoor_temp"],    n)
    v_current = _INT_CURR + COEFF["current_outT"]*v_outT + COEFF["current_clean"]*v_clean + eps_curr
    v_wind    = _INT_WIND + COEFF["wind_current"]*v_current + COEFF["wind_clean"]*v_clean + eps_wind
    v_inT     = _INT_INT  + COEFF["inT_outT"]*v_outT + COEFF["inT_current"]*v_current + COEFF["inT_wind"]*v_wind + eps_inT
    return {"current": np.abs(v_current), "wind": np.abs(v_wind), "inT": v_inT}


# ============================================================================
# 3. FORWARD INTERVENTIONAL INFERENCE  (do-operator; Section 4.2, Table 5, Fig 4)
#    V_outT is sampled from its fitted marginal (approx. 27.43 +/- 2.35 C),
#    severing it from V_clean per the do-operator.
# ============================================================================
def do_operator_simulate(v_clean, voutT_fixed=None, n=N_FORWARD):
    """P(V | do(V_clean = c)) via the shared scm_simulate engine. V_outT is
    sampled from its fitted marginal (severed from V_clean per the do-operator)
    unless voutT_fixed is given. Uses the module-global NumPy RNG; seed it once
    (np.random.seed) before a sequence of calls for reproducibility."""
    if voutT_fixed is None:
        v_outT = np.random.normal(MEANS["outdoor_temp"], STDS["outdoor_temp"], n)
    else:
        v_outT = np.full(n, float(voutT_fixed))
    out = scm_simulate(v_outT, v_clean, np.random, n)
    out["outT"] = v_outT
    return out


def run_forward_trajectory():
    """Table 5: causal effect of cleaning each degraded stage vs. Normal.
    Each interventional distribution is simulated independently from a single
    seeded stream, matching the reported results."""
    np.random.seed(BASE_SEED)
    base = do_operator_simulate(STAGE_BLOCKAGE["Normal"])
    m0 = {k: np.mean(base[k]) for k in ("current", "wind", "inT")}
    rows = [{
        "Stage": "Normal", "Blockage(%)": 0,
        "Vcurrent(A)": m0["current"], "Vcurrent_SD": np.std(base["current"]),
        "dVcurrent(A)": 0.0, "dVcurrent(%)": 0.0,
        "Vwind(m/s)": m0["wind"], "Vwind_SD": np.std(base["wind"]),
        "dVwind(m/s)": 0.0, "dVwind(%)": 0.0,
        "VinT(C)": m0["inT"], "VinT_SD": np.std(base["inT"]),
        "dVinT(C)": 0.0, "dVinT(%)": 0.0,
    }]
    for st in ["Incipient", "Early-warning", "Critical"]:
        d = do_operator_simulate(STAGE_BLOCKAGE[st])
        dcur, dwin, dint = (np.mean(d["current"]) - m0["current"],
                            np.mean(d["wind"]) - m0["wind"],
                            np.mean(d["inT"]) - m0["inT"])
        rows.append({
            "Stage": st, "Blockage(%)": STAGE_BLOCKAGE[st],
            "Vcurrent(A)": np.mean(d["current"]), "Vcurrent_SD": np.std(d["current"]),
            "dVcurrent(A)": dcur, "dVcurrent(%)": dcur / m0["current"] * 100,
            "Vwind(m/s)": np.mean(d["wind"]), "Vwind_SD": np.std(d["wind"]),
            "dVwind(m/s)": dwin, "dVwind(%)": dwin / m0["wind"] * 100,
            "VinT(C)": np.mean(d["inT"]), "VinT_SD": np.std(d["inT"]),
            "dVinT(C)": dint, "dVinT(%)": dint / m0["inT"] * 100,
        })
    return pd.DataFrame(rows)


def plot_figure4(fname="figure4_interventional.png"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle("Interventional Distributions Across Degradation Stages\n"
                 "$do(V_{clean}=c)$, $V_{outT}$ sampled ($\\approx$27.43 $\\pm$ 2.35$^{\\circ}$C)",
                 fontweight="bold")
    np.random.seed(BASE_SEED)
    dists = {st: do_operator_simulate(STAGE_BLOCKAGE[st]) for st in STAGE_ORDER}
    cfg = [("current", "$V_{current}$ — AC Current (A)", "$P(V_{current}\\,|\\,do(V_{clean}=c))$"),
           ("wind",    "$V_{wind}$ — Airflow (m/s)",     "$P(V_{wind}\\,|\\,do(V_{clean}=c))$"),
           ("inT",     "$V_{inT}$ — Indoor Temp. ($^{\\circ}$C)", "$P(V_{inT}\\,|\\,do(V_{clean}=c))$")]
    for ax, (key, xlabel, title) in zip(axes, cfg):
        for st in STAGE_ORDER:
            ax.hist(dists[st][key], bins=60, density=True, alpha=0.55,
                    color=STAGE_COLORS[st], edgecolor="white", linewidth=0.3)
        ax.set_xlabel(xlabel); ax.set_ylabel("Density"); ax.set_title(title)
        ax.grid(True, alpha=0.3); ax.tick_params(labelsize=12 * FONT_SCALE)
    handles = [mpatches.Patch(color=STAGE_COLORS[s], alpha=0.7, edgecolor="none",
               label=f"{s} (C={STAGE_BLOCKAGE[s]}%)") for s in STAGE_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.04), frameon=False)
    plt.tight_layout(rect=[0, 0.03, 1, 0.90])
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")


# ============================================================================
# 4. BACKWARD DIAGNOSTIC INFERENCE  (Algorithm 1; Section 4.3, Figure 5)
# ============================================================================
def map_to_category(vclean):
    """Algorithm 1, MapToCategory: continuous blockage -> degradation stage."""
    for s, (lo, hi) in STAGE_BOUNDS.items():
        if lo <= vclean < hi:
            return s
    return "Critical" if vclean >= 70 else "Normal"


def log_prior(vclean):
    if vclean < 0 or vclean > 100:
        return -np.inf
    return stats.norm.logpdf(vclean, loc=PRIOR_MEAN, scale=PRIOR_STD)


def log_likelihood(vclean, y_obs, v_outT, rng, n=N_LIKELIHOOD):
    """Stochastic forward likelihood (Algorithm 1, lines 8-10): marginalize the
    exogenous terms U by averaging the per-simulation likelihoods across M draws,
    computed in log-space (log-sum-exp) for numerical stability."""
    draws = scm_simulate(v_outT, vclean, rng, n)
    obs_noise = {"current": STDS["ac1_current"] * 0.3,
                 "wind":    STDS["ac1_wind_speed"] * 0.3,
                 "inT":     STDS["indoor_temp"] * 0.3}
    per_draw = np.zeros(n)
    for var, obs in y_obs.items():
        if obs is not None and var in draws:
            per_draw += stats.norm.logpdf(obs, loc=draws[var], scale=obs_noise[var])
    return logsumexp(per_draw) - np.log(n)


def run_chain(y_obs, voutT_observed, seed, init_vclean,
              n_samples=N_MCMC_SAMPLES, n_burnin=N_BURNIN, proposal_std=PROPOSAL_STD):
    """One pseudo-marginal Metropolis-Hastings chain (Algorithm 1, Steps 1-3).

    Feasibility-constrained initialization, retain-on-reject (the accepted
    log-posterior estimate is kept with the state), and adaptation of the
    proposal scale during burn-in.  V_outT is either held (Case B) or sampled
    as an unresolved root cause (Case A)."""
    rng = np.random.default_rng(seed)
    fixed = voutT_observed is not None
    lo_vo, hi_vo = VOUTT_SUPPORT

    # feasibility-constrained initialization
    cur_vc = init_vclean
    cur_vo = voutT_observed if fixed else MEANS["outdoor_temp"]
    cur_lp = log_likelihood(cur_vc, y_obs, cur_vo, rng) + log_prior(cur_vc)
    tries = 0
    while not np.isfinite(cur_lp) and tries < 100:
        cur_vc = rng.uniform(5, 85)
        cur_lp = log_likelihood(cur_vc, y_obs, cur_vo, rng) + log_prior(cur_vc)
        tries += 1

    vc_s, vo_s, acc_b, acc_p = [], [], 0, 0
    for i in range(n_samples + n_burnin):
        p_vc = cur_vc + rng.normal(0, proposal_std)
        p_vo = cur_vo if fixed else cur_vo + rng.normal(0, proposal_std * 0.5)
        lp = log_prior(p_vc)
        vo_ok = fixed or (lo_vo <= p_vo <= hi_vo)
        p_lpost = (-np.inf if (lp == -np.inf or not vo_ok)
                   else log_likelihood(p_vc, y_obs, p_vo, rng) + lp)
        if np.log(rng.uniform()) < p_lpost - cur_lp:      # accept
            cur_vc, cur_vo, cur_lp = p_vc, p_vo, p_lpost
            if i < n_burnin: acc_b += 1
            else:            acc_p += 1
        if i < n_burnin:                                  # adapt during burn-in
            if (i + 1) % ADAPT_INTERVAL == 0:
                rate = acc_b / ADAPT_INTERVAL
                if   rate > TARGET_RATE + 0.05: proposal_std *= 1.3
                elif rate < TARGET_RATE - 0.05: proposal_std *= 0.7
                acc_b = 0
        else:                                             # retain-on-reject
            vc_s.append(cur_vc)
            vo_s.append(voutT_observed if fixed else cur_vo)
    return np.array(vc_s), np.array(vo_s), acc_p / n_samples


def split_rhat(chains):
    m, n = chains.shape
    half = n // 2
    s = np.concatenate([chains[:, :half], chains[:, half:2 * half]], axis=0)
    _, N = s.shape
    W = s.var(axis=1, ddof=1).mean()
    Bv = N * s.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((N - 1) / N * W + Bv / N) / W))


def multichain_ess(chains):
    m, n = chains.shape
    if n < 8:
        return float("nan")
    means = chains.mean(axis=1)
    W = chains.var(axis=1, ddof=1).mean()
    Bv = n * means.var(ddof=1)
    var_plus = (n - 1) / n * W + Bv / n
    acovs = []
    for c in range(m):
        x = chains[c] - means[c]
        f = np.fft.rfft(x, n=2 * n)
        acovs.append(np.fft.irfft(f * np.conj(f), n=2 * n)[:n].real / n)
    rho = 1.0 - (W - np.mean(acovs, axis=0)) / var_plus
    tau, t = 1.0, 1
    while t + 1 < n:
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        tau += 2 * pair
        t += 2
    return float(m * n / tau)


def run_backward(y_obs, voutT_observed=None):
    """Run Algorithm 1 over N_CHAINS over-dispersed chains; return samples and
    convergence diagnostics."""
    inits = np.linspace(10, 80, N_CHAINS)   # over-dispersed starts (10-80%)
    ch_vc, ch_vo, accs = [], [], []
    for c in range(N_CHAINS):
        vc, vo, acc = run_chain(y_obs, voutT_observed, BASE_SEED + 101 * c, inits[c])
        ch_vc.append(vc); ch_vo.append(vo); accs.append(acc)
    L = min(len(x) for x in ch_vc)
    arr = np.array([c[:L] for c in ch_vc])
    vc = np.concatenate(ch_vc)
    return {
        "chains_vclean": ch_vc, "chains_voutT": ch_vo,
        "vclean": vc, "voutT": np.concatenate(ch_vo),
        "mean": float(np.mean(vc)), "sd": float(np.std(vc)),
        "ci": (float(np.percentile(vc, 2.5)), float(np.percentile(vc, 97.5))),
        "stage_probs": {s: float(np.mean([lo <= v < hi for v in vc]))
                        for s, (lo, hi) in STAGE_BOUNDS.items()},
        "acc": float(np.mean(accs)),
        "rhat": split_rhat(arr), "ess": multichain_ess(arr),
        "voutT_fixed": voutT_observed is not None,
    }


# ---- Figure 5 ----
_HIST_BLUE = "#7fa8cf"

def _density(ax, samples, title, xlabel, clean=True):
    ax.hist(samples, bins=50, density=True, color=_HIST_BLUE,
            edgecolor="white", linewidth=0.3, zorder=2)
    if clean:
        xs = np.linspace(0, 100, 400)
        ax.plot(xs, stats.norm.pdf(xs, PRIOR_MEAN, PRIOR_STD), "r-", lw=2.0, zorder=3)
        ax.axvline(PRIOR_MEAN, color="r", ls="--", lw=1.6, zorder=4)
        ax.set_xlim(0, 100)
        for b in (15, 35, 70):
            ax.axvline(b, color="0.55", ls="--", lw=1.0, zorder=1)
        ymax = ax.get_ylim()[1]
        for name, (lo, hi) in STAGE_BOUNDS.items():
            ax.text((lo + min(hi, 100)) / 2, ymax * 0.9, name, ha="center",
                    va="top", fontsize=11 * FONT_SCALE, color="0.35")
    ax.axvline(np.mean(samples), color="k", ls="--", lw=1.6, zorder=4)
    ax.set_title(title, pad=10, fontsize=14 * FONT_SCALE)
    ax.set_xlabel(xlabel); ax.set_ylabel("Density")


def _trace(ax, chains, ylabel, mean_val):
    for ch in chains:
        ax.plot(np.arange(len(ch)), ch, lw=0.4, alpha=0.6, color=_HIST_BLUE)
    ax.axhline(mean_val, color="r", ls="--", lw=1.6)
    ax.set_xlabel("Post-burn-in MCMC iteration"); ax.set_ylabel(ylabel); ax.margins(x=0.01)


def plot_figure5(rA, rB, fname="figure5_backward_posteriors.png"):
    fig = plt.figure(figsize=(13, 16))
    gs = fig.add_gridspec(6, 2, height_ratios=[1.0, 0.72, 0.18, 1.0, 0.72, 0.18],
                          hspace=0.60, wspace=0.24)
    ad1, ad2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    at1, at2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    _density(ad1, rA["vclean"], f"$V_{{clean}}$ Posterior\nmean = {rA['mean']:.2f}%   "
             f"95% CI [{rA['ci'][0]:.2f}, {rA['ci'][1]:.2f}]",
             "$V_{clean}$ — Filter Blockage (%)", clean=True)
    _density(ad2, rA["voutT"], f"$V_{{outT}}$ Posterior\nmean = {np.mean(rA['voutT']):.2f}$^{{\\circ}}$C   "
             f"95% CI [{np.percentile(rA['voutT'],2.5):.2f}, {np.percentile(rA['voutT'],97.5):.2f}]",
             "$V_{outT}$ — Outdoor Temperature ($^{\\circ}$C)", clean=False)
    _trace(at1, rA["chains_vclean"], "$V_{clean}$ (%)", rA["mean"])
    _trace(at2, rA["chains_voutT"], "$V_{outT}$ ($^{\\circ}$C)", np.mean(rA["voutT"]))
    ca = fig.add_subplot(gs[2, :]); ca.axis("off")
    ca.text(0.5, 0.5, f"(a)  P($V_{{clean}}$ | $V_{{current}}$ = {EVIDENCE_CURRENT:.2f} A)",
            ha="center", va="center", fontsize=15 * FONT_SCALE)
    bd, bt = fig.add_subplot(gs[3, :]), fig.add_subplot(gs[4, :])
    _density(bd, rB["vclean"], f"$V_{{clean}}$ Posterior\nmean = {rB['mean']:.2f}%   "
             f"95% CI [{rB['ci'][0]:.2f}, {rB['ci'][1]:.2f}]",
             "$V_{clean}$ — Filter Blockage (%)", clean=True)
    _trace(bt, rB["chains_vclean"], "$V_{clean}$ (%)", rB["mean"])
    cb = fig.add_subplot(gs[5, :]); cb.axis("off")
    cb.text(0.5, 0.5, f"(b)  P($V_{{clean}}$ | $V_{{current}}$ = {EVIDENCE_CURRENT:.2f} A, "
            f"$V_{{outT}}$ = {EVIDENCE_VOUTT_B:.2f}$^{{\\circ}}$C)",
            ha="center", va="center", fontsize=15 * FONT_SCALE)
    fig.suptitle("Posterior distributions over $V_{clean}$ by backward inference",
                 y=0.995, fontsize=16 * FONT_SCALE)
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")


# ============================================================================
# 5. MAIN
# ============================================================================
def _print_backward(label, r):
    p = r["stage_probs"]
    print(f"\n  Case {label} ({'V_outT inferred' if not r['voutT_fixed'] else 'V_outT fixed'}):")
    print(f"    V_clean mean : {r['mean']:.2f}%   95% CI [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]")
    print(f"    stage probs  : " + " | ".join(f"{s} {p[s]*100:.2f}%" for s in STAGE_ORDER))
    print(f"    EW+Critical  : {(p['Early-warning']+p['Critical'])*100:.2f}%")
    print(f"    acceptance {r['acc']:.3f} | split-R-hat {r['rhat']:.4f} | bulk ESS {r['ess']:.0f}")
    if not r["voutT_fixed"]:
        v = r["voutT"]
        print(f"    V_outT mean  : {np.mean(v):.2f} C   95% CI "
              f"[{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]")


if __name__ == "__main__":
    print("=" * 72)
    print("SCM-based forward & backward causal inference  (ADVEI-D-26-08116)")
    print("=" * 72)

    # ---- Forward interventional inference (Section 4.2) ----
    print("\n[1] FORWARD INTERVENTIONAL INFERENCE  (do-operator)  ->  Table 5, Figure 4")
    table5 = run_forward_trajectory()
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(table5[["Stage", "Blockage(%)", "Vcurrent(A)", "dVcurrent(A)", "dVcurrent(%)",
                  "Vwind(m/s)", "dVwind(%)", "VinT(C)", "dVinT(C)", "dVinT(%)"]].to_string(index=False))
    table5.to_csv("table5_interventional_effects.csv", index=False)
    print("  saved table5_interventional_effects.csv")
    plot_figure4()

    # ---- Backward diagnostic inference (Algorithm 1, Section 4.3) ----
    print("\n[2] BACKWARD DIAGNOSTIC INFERENCE  (Algorithm 1)  ->  Section 4.3, Figure 5")
    rA = run_backward({"current": EVIDENCE_CURRENT}, voutT_observed=None)
    rB = run_backward({"current": EVIDENCE_CURRENT}, voutT_observed=EVIDENCE_VOUTT_B)
    _print_backward("A", rA)
    _print_backward("B", rB)
    print(f"\n  A -> B posterior-mean shift: {rB['mean']-rA['mean']:+.2f} pp")
    plot_figure5(rA, rB)

    print("\nDone. Outputs written to the working directory.")
