"""Recompute every number quoted in the progress report.

Usage (from ssol_sim/):  .venv/bin/python scripts/report_numbers.py
Takes a few minutes. Each block prints the report location it backs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twinwings import SSOL, BeamMixture, EpisodeSpec, LidarConfig, TwinWings, doorway_occluder, \
    expected_ranges, run_episode  # noqa: E402
from twinwings.episode import DEFAULT_START  # noqa: E402
from twinwings.likelihoods import sector_pushforward  # noqa: E402
from twinwings.sensor import true_ranges  # noqa: E402

SEEDS = range(5)
ARMS = {"Arm 1": BeamMixture, "SSOL": SSOL}


def header(t):
    """Print a section header."""
    print(f"\n=== {t}", flush=True)


# ---------------------------------------------------------------- Sec. III-C
header("Sec. III-C: alphabet size and number of masks")
m = SSOL()
st, ln, lp, lp0 = sector_pushforward(60, 360, 30, rho=0.5)
print(f"symbols = {m.n_bins} bins + no-return = {m.n_bins + 1};  masks = {len(st)} nonempty + empty = {len(st) + 1}")

# ---------------------------------------------------------------- Table II + Delta = 0 + recovery + runtime
header("Table II: outcomes out of 5 seeds (tau_c = 0.95), incl. Delta = 0 and no-occluder checks")
p95 = {a: [] for a in ARMS}
recovery = {a: [] for a in ARMS}
for nb in (60, 120):
    for asym in (0.0, 0.15, 0.30):
        for occ in (None, "box", "person", "chair"):
            row = []
            for arm, L in ARMS.items():
                outs = []
                for s in SEEDS:
                    r = run_episode(EpisodeSpec(asym=asym, occluder=occ, seed=s), L(), lidar=LidarConfig(n_beams=nb))
                    outs.append(r.outcome())
                    if nb == 60:
                        p95[arm].append(np.percentile(r.update_ms, 95))
                    if nb == 60 and asym == 0.30 and occ == "box":
                        i = np.flatnonzero(r.masses[:, 0] >= 0.95)
                        i = i[r.times[i] > r.spec.dwell]
                        recovery[arm].append(r.times[i[0]] if len(i) else np.nan)
                row.append(f"{arm}: W={outs.count('wrong')} C={outs.count('correct')} A={outs.count('abstain')}")
            print(f"  {nb:3d} beams  asym {asym:.2f}  {str(occ):6s}  " + "   ".join(row), flush=True)

header("Sec. V: recovery time after the box leaves (asym 0.30, 60 beams, seeds 0-4)")
for arm in ARMS:
    print(f"  {arm}: {np.round(recovery[arm], 1)} s")

header("Sec. IV: runtime, median over 60-beam episodes of the per-episode p95 update time")
for arm in ARMS:
    print(f"  {arm}: {np.median(p95[arm]):.1f} ms  (max p95 {np.max(p95[arm]):.1f} ms)")

# ---------------------------------------------------------------- beams hidden by person / chair
header("Sec. V: mean beams hidden while the occluder stands in D (60 beams, asym 0.30, seeds 0-4)")
for occ in ("box", "person", "chair"):
    vals = []
    for s in SEEDS:
        r = run_episode(EpisodeSpec(asym=0.30, occluder=occ, seed=s), BeamMixture())
        vals.append(r.n_occluded[r.times <= r.spec.dwell].mean())
    print(f"  {occ:6s}: {np.mean(vals):.2f}")

# ---------------------------------------------------------------- per-scan gap + SSOL posterior
header("Sec. V 'Mechanism': per-scan log-likelihood gap, true minus wrong wing (box, noise-free scan)")
for nb in (60, 120):
    cfg = LidarConfig(n_beams=nb)
    w = TwinWings(0.30)
    z, _ = true_ranges(w, DEFAULT_START, doorway_occluder(w, "box", 0).shapes(0), cfg)
    R = expected_ranges(w, np.stack([DEFAULT_START, w.alias(DEFAULT_START, 1)]), cfg)
    gaps = {}
    for a, L in ARMS.items():
        ll = L().log_likelihood(z, R)
        gaps[a] = ll[0] - ll[1]
    print(f"  {nb:3d} beams:  Arm 1 {gaps['Arm 1']:+.2f}   SSOL {gaps['SSOL']:+.2f}")

cfg = LidarConfig()
w = TwinWings(0.30)
z, occluded = true_ranges(w, DEFAULT_START, doorway_occluder(w, "box", 0).shapes(0), cfg)
R = expected_ranges(w, np.stack([DEFAULT_START, w.alias(DEFAULT_START, 1)]), cfg)
pb, pa = SSOL().occlusion_posterior(z, R)
header("Sec. V: SSOL occlusion posterior (box, 60 beams)")
print(f"  truly hidden beams {np.flatnonzero(occluded)}")
print(f"  Wing A: P(occluder) = {pa[0]:.3f}, beams with P > 0.5: {np.flatnonzero(pb[0] > 0.5)}")
print(f"  Wing B: P(occluder) = {pa[1]:.3f}, beams with P > 0.5: {np.flatnonzero(pb[1] > 0.5)}")

# ---------------------------------------------------------------- Table III
header("Table III: one hidden beam")
log_f, log_g = SSOL().log_emissions(z, R)
b = np.flatnonzero(occluded)[0]
_, _, p, p0 = SSOL().mask_prior(60)
three = p[(st == 0) & (ln == 3)][0]
print(f"  beam {b}: z = {z[b]:.2f}, Wing A expects {R[0, b]:.2f}, Wing B expects {R[1, b]:.2f}")
print(f"  f_A {log_f[0, b]:.2f}   g_A {log_g[0, b]:.2f}   f_B {log_f[1, b]:.2f}   "
      f"prior empty {np.log(p0):.2f}   prior 3-beam {np.log(three):.2f}")
print(f"  saving per beam g_A - f_A = {log_g[0, b] - log_f[0, b]:.2f};  prior cost = {np.log(p0) - np.log(three):.2f};  "
      f"wall-hit advantage f_B - g_A = {log_f[1, b] - log_g[0, b]:.2f}")

# ---------------------------------------------------------------- sampling luck (design change)
header("Sec. III-B: best-particle gap from sampling alone, standard (unpaired) init, box, asym 0.30")
gaps = []
for s in range(20):
    rng = np.random.default_rng(s)
    parts = []
    for k in range(2):
        c = w.alias(DEFAULT_START, k)
        parts.append(np.column_stack([c[0] + rng.normal(0, 0.3, 250), c[1] + rng.normal(0, 0.3, 250),
                                      c[2] + rng.normal(0, 0.2, 250)]))
    ll = BeamMixture().log_likelihood(z, expected_ranges(w, np.vstack(parts), cfg))
    gaps.append(abs(ll[:250].max() - ll[250:].max()))
print(f"  |best A - best B| over 20 draws: median {np.median(gaps):.0f} nats, range {np.min(gaps):.0f}-{np.max(gaps):.0f}")
