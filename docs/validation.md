# Validation results

This page records the comparisons used to choose bezpy's default methods.
Where an older method and the current default differ, the older one remains
available by name (see [Units and conventions](conventions.md#method-options)).

Results come from three sources:

- `benchmarks/validation_harness.py` scores options against a synthetic
  truth (built on `bezpy.validation`).
- `benchmarks/validation_harness_real.py` compares options on real
  observatory and MT data for the May 2024 (Gannon) and October 2003
  (Halloween) storms. It downloads its inputs on first run.
- Unit tests that encode a comparison directly; they are named in each
  section.

A few results below came from one-off studies whose scripts are not in the
repository; they are marked as such. Re-run the harnesses and update this
page when the code they exercise changes.

## The synthetic truth

`bezpy.validation.synthetic_scenario` builds a two-layer conductivity
structure that varies smoothly in space (surface resistivity, basement
contrast, and layer thickness all vary) and drives it with a spatially
uniform, band-limited source (120 s to 8 h). Under uniform B the true E at
any point is an exact frequency-domain product with the local layered
impedance, and the true voltage along a line is a dense (1 km) quadrature of
that field, so the reference makes no method assumptions.

Harness settings for the tables below: seed 0, 8192 samples at 60 s, a 5×5
site grid, and three lines of about 80, 500, and 900 km.

## Impedance band edges (`extrapolate=`)

Measured impedances cover a finite period band. Outside it, bezpy can either
set Z to zero (`extrapolate="zeros"`, the behavior before this release) or
continue it with the half-space sqrt(f) asymptote anchored at the band edge
(`extrapolate="asymptotic"`, the default).

**Synthetic truth.** Impedances sampled from the true Z at 31 periods,
E computed through the production code, relative RMS E error at the sites:

| impedance band | `"zeros"` | `"asymptotic"` |
| --- | --- | --- |
| 300–7,200 s | 0.648 | **0.030** |
| 600–3,600 s | 0.819 | **0.066** |

The band-stop discards out-of-band signal that the source carries, while the
asymptotic continuation recovers it to a few percent even though the layered
truth does not follow the half-space asymptote exactly. This is the
short-line error mechanism described by Kelbert & Lucas (2020), Table 3.

**Real storms.** 342 EMTF sites in the box (-110, 35, -100, 45), five
observatories (BOU, FRD, TUC, NEW, FRN). Ratio of peak |E| per site under
`"asymptotic"` to peak |E| under `"zeros"`:

| storm | sites | median | p90 | max | min |
| --- | --- | --- | --- | --- | --- |
| 2024-05 Gannon | 342 | 1.009 | 1.061 | 7.01 | 0.876 |
| 2003-10 Halloween | 342 | 1.022 | 1.176 | 5.86 | 0.870 |

Real MT bands (typically 7 to ~30,000 s) are truncated much less than the
synthetic stress test, so a typical site changes by 1–2%. The largest ratios
in both storms come from one survey (`NCP19*`) whose transfer functions stop
near 1,190 s, which is the truncated-band case the synthetic test targets.
The sites where `"asymptotic"` is 10–13% lower have ordinary bands; the
continued tail adds out-of-band content with its own phase, which can reduce
the peak. No site produced a non-finite value.

**Default:** `extrapolate="asymptotic"` for `Site3d.calcZ`,
`SiteCollection.convolve_fft`, `calc_geoelectric_field`, and
`TelluricResponse`. Pass `extrapolate="zeros"` to reproduce older results.

Tests: `tests/test_kernels.py` (band-edge section),
`tests/test_validation.py`.

## Interpolating E along lines (`how=`, `resample_km=`)

Line voltages need E between MT sites. `how="delaunay"` blends the three
surrounding sites with barycentric weights in a gnomonic projection;
`how="nn"` uses the nearest site.

**Synthetic truth, harness settings above** (relative RMS voltage error):

| how | resample_km | error |
| --- | --- | --- |
| nn | — | 0.040 |
| nn | 5 | 0.050 |
| nn | 1 | 0.049 |
| delaunay | — | 0.108 |
| delaunay | 5 | 0.039 |
| delaunay | 1 | **0.037** |

An earlier version of this comparison favored nearest-neighbor by about 3×.
Most of that gap was a bug present since the first release: the gnomonic
projection used for the Delaunay weights was applied to line points but not
to site points. With that fixed (regression test
`tests/test_tl.py::test_delaunay_vertex_at_site_gets_full_weight`), Delaunay
with resampling is the most accurate option. The bug affected published
Delaunay-based voltages at the few-percent level.

**Denser and rougher synthetic cases** (one-off study, script not in the
repository). Site spacing swept from 185 to 56 km and conductivity roughness
`r` (wavelengths of the layered structure across a Minnesota-sized domain)
from 1 to 4. Held-out E, relative RMS error:

| roughness | spacing | delaunay (gnomonic) | delaunay (plate carrée) | nn |
| --- | --- | --- | --- | --- |
| r=1 | 56 km | **0.045** | 0.101 | 0.183 |
| r=1 | 79 km | **0.129** | 0.222 | 0.300 |
| r=1 | 111 km | **0.237** | 0.362 | 0.357 |
| r=1 | 185 km | **0.453** | 0.502 | 0.517 |
| r=2 | 56 km | **0.262** | 0.373 | 0.460 |
| r=2 | 111 km | **0.539** | 0.554 | 0.749 |
| r=4 | 56 km | 0.572 | 0.576 | **0.511** |
| r=4 | 185 km | **0.784** | 0.784 | 0.844 |

Line voltages, r=1, averaged over spacings:

| line length | delaunay (gnomonic) | delaunay (plate carrée) | nn |
| --- | --- | --- | --- |
| < 20 km | **0.230** | 0.278 | 0.373 |
| ~40 km | **0.286** | 0.327 | 0.488 |
| ~120 km | **0.368** | 0.458 | 0.551 |
| ~300 km | 0.662 | **0.606** | 0.797 |

Gnomonic Delaunay is the most accurate scheme in 9 of 12 held-out cells and
the Delaunay variants win 29 of 32 voltage cells. Its advantage over `nn`
grows as sites get sparser, until the field is badly undersampled (r=4),
where every scheme has 50–85% error and the choice no longer matters. The
two projections differ from each other by a median 21% in line voltage, so
the projection is not a negligible detail; gnomonic is the better of the
two.

**Real storm** (one-off study, script not in the repository). May 2024,
263 long-period Minnesota-region MT sites after screening, SECS-interpolated
B, 1140 lines with peak voltage above 0.5 V. Difference in peak |V| between
`delaunay` and `nn`:

| lines | p50 | p90 | p99 |
| --- | --- | --- | --- |
| all | 18.8% | 58.3% | 166% |
| length 0–20 km | 22.7% | 61.5% | 200% |
| length 20–50 km | 14.9% | 51.8% | 86% |
| length 50–100 km | 14.2% | 48.7% | 65% |
| length 100–200 km | 6.5% | 56.9% | 63% |
| nearest site 0–20 km | 11.0% | 31.8% | 54% |
| nearest site 20–35 km | 20.8% | 60.5% | 113% |
| nearest site 35–50 km | 23.2% | 61.6% | 264% |
| nearest site 50–80 km | 39.3% | 88.5% | 152% |

The schemes disagree most for short lines and sparse coverage, the same
pattern as the synthetic cases, where Delaunay is the more accurate.
Gnomonic and plate-carrée projections differ by 14% / 60% / 339%
(p50/p90/p99) on the same lines. On lines with a fitted 100-year voltage
above 5 kV, switching to `nn` moves the median peak voltage by 16%.

**Default:** `how="delaunay"` with the gnomonic projection; use
`resample_km` of about 5 when building kernels. Where MT coverage is much
coarser than the spatial scale of the conductivity structure, every scheme
has errors of 50% or more, and results there should carry a correspondingly
large uncertainty.

## SECS fitting method (`method=`, `robust=`)

**Synthetic stress test** (`bezpy.validation.score_fitting_methods`): a 6×6
network, ~40% white noise, a 20-sample station dropout, and a persistent
single-station baseline jump. Held-out prediction RMSE, 240 steps at 60 s:

| method | RMSE (nT) |
| --- | --- |
| lstsq (default) | 1.315 |
| lstsq, `robust="huber"` | 1.309 |
| lstsq, `robust="bisquare"` | 1.341 |
| kalman, `tau=600` | **0.946** |
| kalman, gated at 4σ | 1.110 |

The Kalman smoother averages noise across time steps and carries through
the dropout. Robust fitting barely matters here, because the noise is dense
rather than concentrated in one station. Innovation gating does not help
against a persistent baseline jump, which the filter absorbs after a few
steps; gating is for transient spikes.

**Real storms** (`benchmarks/validation_harness_real.py`): leave-one-out over
BOU, FRD, TUC, NEW, and FRN, with each window linearly detrended first (SECS
models the disturbance field, not each station's baseline):

| storm | method | RMSE (nT) | MAE (nT) | correlation |
| --- | --- | --- | --- | --- |
| 2024-05 Gannon | lstsq | 91.562 | 57.611 | 0.643 |
| 2024-05 Gannon | lstsq, huber | 94.907 | 60.324 | 0.567 |
| 2024-05 Gannon | kalman, `tau=3600` | 91.470 | 57.570 | 0.644 |
| 2003-10 Halloween | lstsq | 72.561 | 45.435 | 0.605 |
| 2003-10 Halloween | lstsq, huber | 78.324 | 49.076 | 0.537 |
| 2003-10 Halloween | kalman, `tau=3600` | 71.951 | 45.266 | 0.611 |

With `SECSInterpolator.loo_score`, `epsilon` makes no difference between
0.01 and 0.2 on this sparse network, and increasing `tau` from 300 s to
7200 s lowers the mean RMSE only slightly (91.56 to 91.45 nT for Gannon,
72.12 to 71.93 nT for Halloween).

On real data Kalman improves on lstsq by under 1%, so the synthetic 30%
is an upper bound for heavily corrupted networks. `robust="huber"` makes
both storms worse (+3.7% and +8.0% RMSE), because large storm excursions are
real signal that the robust fit partly downweights.

**Default:** `method="lstsq"`. Consider `method="kalman"` for sparse or gappy
networks, tuning `tau` with `loo_score`; avoid `robust=` for storm studies.
For real-time use, `smoother=False` keeps the Kalman filter causal.

## Network GIC (`bezpy.tl.network`)

`Network` solves the DC-equivalent network of transmission lines, grounded
transformer windings, and substation grounding (Lehtinen & Pirjola, 1985)
for the current through each transformer neutral.

**Reference case.** The EPRI 21-bus GIC test system (Horton et al., 2012)
ships as `Network.epri21_benchmark()`. Its topology is taken from
`lanl-ansi/PowerModelsGMD.jl` (`test/data/matpower/epri21.m`), and the
tests compare against that project's independent PowerWorld results for the
same system (`test/data/pw_csv/verification/EpriCase_Mar2012_GICXformer_1Vkm.csv`).

For every generator step-up transformer, bezpy's current is 2.995–2.996
times the PowerWorld value. `Network` solves the single-line equivalent
circuit (three phases lumped into one branch), while TPL-007 effective GIC
is reported per phase; dividing by three matches PowerWorld to better than
0.2%. Two-winding and autotransformer cases use the TPL-007 effective-GIC
formula (`effective_gic`, `|a*I_high + b*I_low|`), which was not compared
against PowerWorld. Those are instead checked through invariants that hold
under any convention: Kirchhoff's current law to machine precision, equal
currents in identical parallel branches, and zero current through a
transformer with both windings ungrounded.

**Reported quantity.** `Network.neutral_currents` (and `gic_matrix`)
return the total single-line-equivalent current. Divide by three for the
per-phase values most other tools report.

Tests: `tests/test_network.py`, including
`test_gic_matrix_matches_direct_solve` (the precomputed kernel reproduces a
direct solve) and `tests/test_pipeline.py::test_scan_network_reduces_gic`
(GIC reductions do not depend on the scan chunk size).

## Uncertainty propagation

bezpy propagates the reported impedance variance (`Z_var`) to E and V in
two ways. In both, uncertainty from spatial interpolation (for example,
`delaunay` versus `nn` above) is not included.

### Ensemble (`n_realizations=`)

`calc_geoelectric_field(..., n_realizations=)` and `scan(...,
n_realizations=)` redraw each site's impedance within its `Z_var`
(`Site3d.perturbed`: an independent complex Gaussian per period and
component, `Z_std = sqrt(Z_var / 2)` on each of the real and imaginary
parts) and rerun the calculation for each draw. In `scan`, each realization
is drawn once for the whole record, not per chunk.
`calc_geoelectric_field(..., perturb_b=True)` also draws B within the SECS
prediction variance, independently per sample. Real SECS errors are
correlated in time, so this is an approximation; `scan` does not propagate B
uncertainty.

**Calibration.** `bezpy.validation.score_ensemble_calibration` corrupts a
known 1-D impedance with the same noise model the ensemble draws from and
counts how often the true E falls within ±1 ensemble standard deviation
(nominally 68%):

| configuration | periods | relative Z std | coverage at 1σ |
| --- | ---: | ---: | ---: |
| default band (7–30,000 s) | 31 | 0.05 | 0.617–0.625 (2 seeds) |
| wider, denser band | 60 | 0.05 | 0.647 |
| larger error | 31 | 0.10 | 0.623 |
| test-suite configuration | 31 | 0.05 | 0.607–0.627 (2 seeds) |

Coverage is consistently 0.60–0.65, slightly below nominal, so the ensemble
spread is somewhat too narrow. The cause is the smoothing spline that
`Site3d.calcZ` fits when `Z_var` is available: it damps noise in the measured
and redrawn impedances but not in the noise-free truth.

Tests: `tests/test_mt_site.py::test_perturbed_*`,
`tests/test_pipeline.py::test_calc_geoelectric_field_n_realizations_*` and
`test_scan_n_realizations_*`,
`tests/test_validation.py::test_ensemble_calibration_covers_truth_near_nominal_rate`
(requires coverage between 0.45 and 0.80).

### Analytic (`return_var=`)

`calc_geoelectric_field(..., return_var=True)` and
`SiteCollection.convolve_fft(..., return_var=True)` propagate `Z_var`
linearly. `Site3d.z_sensitivities` computes a central-difference Jacobian of
the production `calcZ` (spline fit and band-edge extrapolation), which is
pushed through the same convolution as the point estimate so that
correlations between frequencies are kept. `calc_voltages(...,
return_var=True)` then applies `var(V) = sum_j L_j^2 var(E_j)`, which is
exact.

The Jacobian itself is correct: in the near-linear regime (relative std
0.02–0.03) the analytic variance matches the Monte Carlo spread around the
same measured site to within 3–25%, and
`test_z_param_jacobian_matches_independent_finite_difference` checks it
against an independent finite difference.

**Calibration.** The same scenario as the ensemble, using `Ex_var` as the
band:

| seed | coverage at 1σ |
| ---: | ---: |
| 0 | 0.325 |
| 1 | 0.372 |
| 2 | 0.360 |

This is well below nominal and below the ensemble. The squared error against
the truth runs 3–5 times `Ex_var` at every site, and the gap does not shrink
as the noise level is reduced or the finite-difference step is varied. The
cause is that FITPACK chooses the smoothing-spline knots from the one
measured realization; the Jacobian is exact for those knots, but the truth
and other realizations would be fit with different knots. The ensemble
captures this because each draw refits the spline.

**Recommendation:** use `n_realizations` for reported uncertainty. Treat
`return_var` as a lower bound; the true uncertainty is likely several times
larger.

Tests: `tests/test_mt_site.py` (`test_z_param_jacobian_*`,
`test_convolve_fft_return_var_*`),
`tests/test_pipeline.py::test_calc_geoelectric_field_return_var` and
`test_calc_voltages_return_var`,
`tests/test_validation.py::test_analytic_calibration_is_undercovering_but_not_broken`
(requires coverage between 0.20 and 0.55).

## Defaults checked by unit tests

- **Gap handling** (`gaps="mask"` versus interpolating and dropping):
  `tests/test_secs.py::test_gap_masking_beats_drop`. Masking is more
  accurate on gappy synthetic data and identical to a full fit where there
  are no gaps.
- **Detrending** (`detrend="linear"` with a Tukey taper versus a median
  detrend): `tests/test_mag_processing.py::test_linear_taper_beats_median_on_leakage`.
  The taper leaks under 1% of the broadband power of the untapered version
  on a trending record.
- **Continuous scan versus storm windows**:
  `tests/test_pipeline.py::test_scan_finds_index_invisible_event` (a local
  burst outside any index-selected storm window is found by `scan`) and
  `test_scan_chunk_invariance` (results do not depend on chunk size).
- **Tail statistics** (`method="gpd"` versus `"lognormal-2019"`):
  `tests/test_stats.py::test_methods_diverge_on_heavy_tail` and
  `test_gpd_profile_ci_coverage`.

## Variometer despiking (`bezpy.mag.despike`, `despike_obs=`)

Variometer data distributed through FDSN by USGS and EarthScope contain
isolated wild samples, multi-minute saturation at about ±10⁵ nT, and
baseline steps (instrument re-zeroing, and a channel change from `LF` to
`BF` around December 2024). Minute-to-minute changes of up to 3×10⁵ nT
appear at almost every station, compared with a few hundred nT/min in real
mid-latitude storms. These artifacts add high-frequency energy, which is the
band that drives E.

One-off study (script not in the repository): ratio of per-site peak |E|
for CONUS long-period sites computed with variometers added to the
observatory network versus observatories alone. Adding correct stations
should leave the ratio near 1. Despiking uses `window="31min"`, `nsig=6`,
`sig_floor=3` nT.

| storm (channel era) | raw median | raw p90 | raw max | despiked median | despiked p90 | despiked max |
|---|---|---|---|---|---|---|
| 2024-08 (LF) | 0.88 | 1.23 | 4.20 | 1.04 | 1.67 | 3.42 |
| 2025-11 (BF) | 1.29 | 7.13 | 27.6 | 1.03 | 1.43 | 2.42 |
| 2026-01 (BF) | 1.37 | 6.50 | 47.5 | 0.91 | 1.14 | 1.65 |
| 2026-07 (BF) | 2.31 | 11.8 | 55.1 | 0.92 | 1.50 | 2.47 |

At College, Alaska, despiked variometer dB/dt keeps a 0.819 correlation with
the co-located CMO observatory and keeps the storm peak. A baseline step
without an accompanying spike is deliberately left alone: `prepare` removes
the baseline per window, so a step only matters when it falls inside the
analysis window, in which case mask around it or split the window.

Tests: `tests/test_mag_processing.py::test_despike_*`,
`tests/test_pipeline.py::test_despike_obs_recovers_field_from_spiked_observatory`.

## TPL-007 beta factors (`bezpy.tpl007.beta_factor`)

`beta_factor` computes the NERC TPL-007 Earth-conductivity scaling factor
from an impedance, so a measured 3-D impedance can replace the standard's
tabulated 1-D value.

**Reference values.** TPL-007-4 Attachment 1, Table 3, lists `beta` for 28
named 1-D Earth models, 22 of which ship with bezpy
(`bezpy.mt.get_1d_site`). Running those models through `beta_factor` and
comparing with the table tests the layered-Earth impedance, the
convolution, and the normalization against independent numbers.

**Limitation.** `beta` is defined using NERC's reference geomagnetic
waveform (the March 1989 Ottawa record scaled to 60° geomagnetic latitude),
which bezpy does not redistribute. The comparison below uses a synthetic
storm band-limited to 100–10,000 s instead, and the standard notes that the
factors depend on the frequency content of the storm. **This comparison
therefore does not yet validate `beta_factor` to better than about 0.1.**

| driver | Spearman | median abs. error | median bias |
| --- | --- | --- | --- |
| test fixture (16,384 samples, seed 1989) | 0.918 | 0.116 | −0.11 |
| longer (32,768 samples, 8 seeds) | 0.973 | 0.058 | −0.054 |

Individual models agree closely (PT1 1.18 vs 1.17, FL1 0.77 vs 0.76, BR1 0.23
vs 0.22, CO1 0.26 vs 0.27), but 18 of 22 computed values are below the table.
Changing the driver's spectral slope between 0.5 and 2.5 leaves the bias at
−0.05 to −0.12. The single-frequency ratio `|Z_model(f)| / |Z_quebec(f)|`
matches Table 3 best in the 600–1,200 s band for every model checked:

| period | BOU | PB1 | IP1 | IP4 | CP2 | PT1 | FL1 | AP1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 60 s | 0.07 | 0.27 | 0.70 | 0.12 | 1.39 | 1.15 | 0.73 | 0.26 |
| 600 s | 0.22 | 0.56 | 0.95 | 0.34 | 0.81 | 1.26 | 0.70 | 0.29 |
| 1200 s | 0.32 | 0.67 | 0.96 | 0.47 | 0.67 | 1.16 | 0.75 | 0.33 |
| 12000 s | 0.71 | 1.11 | 1.17 | 1.04 | 0.54 | 1.22 | 1.04 | 0.47 |
| **Table 3** | **0.28** | **0.62** | **0.94** | **0.41** | **0.95** | **1.17** | **0.76** | **0.33** |

This suggests that the remaining bias comes from which periods set the peak
of the synthetic driver, not from the implementation, but it does not prove
it. A bias of −0.05 is 5–15% of a typical `beta`. Before using
`beta_factor` in a compliance filing, run it with NERC's reference waveform:
the bias should then disappear. `beta_factor` warns when the supplied
waveform does not reproduce the reference model's 8 V/km.

Tests: `tests/test_tpl007.py` (checks rank ordering and a median absolute
error of at most 0.15).

## Open questions

- **Measured E.** None of the comparisons above uses measured geoelectric
  fields (for example the USGS electric-field monitoring at BOU) as ground
  truth; bezpy has no reader for that data yet.
- **TPL-007 beta.** Repeat the Table 3 comparison with NERC's reference
  waveform (available from the TPL-007 Related Information page).
- **Analytic uncertainty.** Averaging the Jacobian over several resampled
  knot configurations might close part of the gap with the ensemble.
- **Interpolation uncertainty.** The spread between interpolation schemes is
  not yet reported as an uncertainty term alongside the propagated `Z_var`.
- **Correlated B errors.** `perturb_b` draws independent noise per sample; a
  temporally correlated model of SECS prediction error would be more
  realistic.
- **Mixed interpolation.** An interpolate-B, local-Z scheme for line
  voltages across sharp conductivity contrasts has not been compared.
