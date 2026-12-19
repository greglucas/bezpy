# Changelog

## 0.6.0 (2026-12-19)

### Fixed

- **MT transfer function downloads**: IRIS's SPUD service
  (`ds.iris.edu/spud`, `ds.iris.edu/spudservice`) was retired when EarthScope
  moved its data products to the cloud, so `search_mt`, `download_mt_search`,
  and `download_mt_spud` failed with HTTP 404. They now use EarthScope's EMTF
  archive (`data.earthscope.org/archive/seismology/products/emtf/`) and the
  site catalog behind its EMTF portal. Search results identify transfer
  functions by EMTF `product_id` (and archive `path`) instead of `spud_id`,
  and the cached index is rebuilt automatically from the new catalog. An
  index that is missing years because a catalog download failed is retried on
  the next search instead of being cached.
- New `download_mt_earthscope(product_id)` downloads one transfer function,
  with `emtf_xml_url`, `emtf_archive_path`, and `emtf_portal_url` helpers.
- `download_mt_spud` and the `spud_*_url` helpers raise `SpudRetiredError`
  for numeric SPUD ids, which have no equivalent on the new archive;
  `download_mt_spud` still accepts a product id, with a `DeprecationWarning`.

### Changed

- **Breaking**: `search_mt` results no longer have a `spud_id` column; they
  have `product_id` and `path` instead, and `download_mt_search` and
  `download_mt_earthscope` take those. `search_mt(country=...)` now matches the
  end of the site name, because the EarthScope catalog has no country field.
  The old SPUD index cache file is no longer read and can be deleted.

## 0.5.0 (2026-12-06)

This release grows bezpy from a set of per-paper utilities into a complete
B → E → V → GIC hazard-analysis package: data acquisition, magnetic-field
interpolation, chunked multi-decade scans, network GIC, tail statistics, and
uncertainty propagation. `docs/validation.md` records the comparisons behind
the default methods.

**Some numerical results change.** Read "Result-changing fixes" below before
comparing against results computed with 0.1.x.

### Requirements

- **Python 3.12 or newer** is required (0.1.1 required 3.9). Dependency
  floors are the earliest releases with CPython 3.12 wheels: numpy 1.26,
  pandas 2.1.1, scipy 1.11.2, shapely 2.0.2.
- Optional features are installed as extras: `data`, `secs`, `plotting`,
  `waveforms`, `iris`.

### Result-changing fixes (read before reproducing published numbers)

- **Delaunay interpolation weights**: the gnomonic projection was applied to
  transmission-line points but not site points when building Delaunay weights
  (line points were divided by cos(c), sites were not), skewing the weights
  since the original package. Voltages computed with `how="delaunay"` change
  by a few percent relative to the published 2019/2020 workflows. This was a
  bug, not a method, so there is **no option to restore it**; install
  bezpy 0.1.1 if you need the old numbers exactly.
- **EMTF sign convention**: `read_xml` now conjugates impedances from files
  declaring the `exp(-i omega t)` convention, so every `Site3d` carries the
  package's `exp(+i omega t)` convention. Previously such files silently
  produced time-reversed impulse responses.
- **Impedance spline weighting**: periods with non-finite or non-positive `Z_var` are
  now excluded from the interpolating spline. Previously a single NaN
  variance (e.g. from a gridded-product row without an error column) made an
  entire impedance component — and every E field computed from it — NaN.
- **Unknown impedance uncertainty**: `apparent_resistivity(..., Z_var=None)`
  now returns NaN uncertainty arrays instead of fabricating a finite unit
  error. Central apparent resistivity/phase values are unchanged, but code
  that treated the old synthetic error as measured uncertainty must be
  updated.
- **Legacy EDI uncertainty rotation**: independent impedance/tipper variances
  are now rotated with squared tensor coefficients instead of rotating
  standard errors as if they were field values. EDI files declaring the
  opposite Fourier sign are conjugated into bezpy's convention on read.
- **`leave_one_out` band coherence** was computed on an interleaved Bx/By
  sequence and is now computed per component and averaged. Coherence-based
  skill scores from earlier runs are unreliable; RMSE/MAE/correlation scores
  were always correct.
- **`extrapolate` default changed `"zeros"` -> `"asymptotic"`** (a new default rather
  than a bug fix; see "Impedance band edges" in `docs/validation.md`). `Site3d.calcZ`, `SiteCollection.convolve_fft`,
  `calc_geoelectric_field`, and `TelluricResponse` all switch: impedances are
  now continued past the measured period band with the physical half-space
  sqrt(f) asymptote instead of hard-zeroed. E computed from `Site3d`/gridded
  (band-limited) impedances without an explicit `extrapolate=` will change --
  typically a few percent, more for narrow-banded sites/surveys where the
  measured band falls well short of the storm timescale. Pass
  `extrapolate="zeros"` explicitly to reproduce old numbers; `Site1d`
  (physical, always-valid) sites are unaffected.

### New

**Data acquisition (`bezpy.data`, `pip install "bezpy[data]"`)**

- Observatory magnetic data from USGS/NRCan, INTERMAGNET, and the BGS World
  Data Centre (`source="wdc"`, reaching back before the real-time services),
  stored as netCDF by source and quality level and merged into a
  best-available series on load. IAGA-2002 ingest.
- EarthScope SPUD EMTF transfer functions: `search_mt` and
  `download_mt_search` by region, survey, or quality rating.
- Transmission-line geometries from an HIFLD-derived ArcGIS service.
- Dst and Kp activity indices (`fetch_index`).
- `download_zenodo_file` for checksum-verified research datasets.

**Magnetic fields (`bezpy.mag`)**

- `SECSInterpolator`: SECS interpolation between observatories (pysecs 0.4)
  with least-squares or Kalman fitting, per-sample gap masking, prediction
  variances, `predict_grid`, `loo_score`, and `transfer_matrix`.
- `combine_observatories`, `prepare`, `trim_pad`: combine records, detrend,
  taper, and pad for FFT convolution.
- `despike`: iterated Hampel filter for spikes, saturation, and steps in
  variometer data; also available as `despike_obs=` in the pipeline.

**Magnetotellurics (`bezpy.mt`)**

- Readers for EDI, Z-files (including ZIP archives), and ModEM gridded
  impedance products, alongside EMTF XML.
- `SiteCollection` with batched FFT convolution and a canonical netCDF form
  (`to_netcdf` / `from_netcdf`).
- `extrapolate="asymptotic"` band-edge continuation (now the default).
- `screen_impedance` / `screen_sites`: physical-plausibility and spatial
  outlier screening.

**Lines and networks (`bezpy.tl`)**

- `tl.kernels`: precomputed voltage kernels (`voltage_matrix`) and power-line
  telluric response functions (`TelluricResponse`, Kelbert & Lucas 2020),
  including multiple observatory inputs through SECS; netCDF round trip.
- `tl.network.Network`: DC network GIC solve (Lehtinen & Pirjola) from line
  voltages to transformer neutral currents, `gic_matrix`, `effective_gic`,
  and the EPRI 21-bus benchmark (`Network.epri21_benchmark()`).
- `TransmissionLine.resampled`, `filter_bbox`, `filter_polygon`,
  `tl.utils.delaunay_weights`.

**Workflows**

- `bezpy.calc_geoelectric_field`, `bezpy.calc_voltages`, and
  `bezpy.calc_substation_fields` for single storm windows.
- `bezpy.pipeline.scan`: chunked scan of a full record with streaming
  maxima, exceedances, and quantiles; resumable from a netCDF checkpoint and
  parallel with `workers=`. Results do not depend on chunk size.
- `bezpy.pipeline.storm_scan` for catalog windows, and `bezpy.storms`
  (`find_storms`, `find_events`) for storm and event catalogs.
- `bezpy.pipeline.Nowcast`: causal real-time E and V from streaming B,
  using time-domain impulse responses. See
  `docs/tutorials/operational.md` for its measured latency and accuracy.
- `bezpy` command-line tool: `download`, `update`, `scan`, `nowcast`.

**Statistics and uncertainty**

- `bezpy.stats.return_level`: peaks-over-threshold GPD (default), GEV, and
  the 2019 lognormal method, always with a confidence interval (profile
  likelihood or bootstrap); optional shape prior for small samples.
- Ensemble uncertainty: `n_realizations=` redraws impedances within `Z_var`
  (and optionally B within the SECS variance with `perturb_b=True`).
  Calibrated coverage is slightly below nominal.
- Analytic uncertainty: `return_var=True` propagates `Z_var` linearly. It
  substantially underestimates the true error; treat it as a lower bound.
  See "Uncertainty propagation" in `docs/validation.md`.
- `bezpy.validation`: leave-one-out scores and the synthetic benchmarks used
  to choose defaults.

**Compliance**

- `bezpy.tpl007`: NERC TPL-007 `beta_factor` from measured impedances,
  `alpha_factor`, `peak_geoelectric_field`, `tabulated_beta`, and the
  reference Quebec model. Agreement with the standard's Table 3 is about
  0.1 in `beta` with a synthetic driver; see "TPL-007 beta factors" in
  `docs/validation.md` before using it for a filing.

**Plotting and documentation**

- `bezpy.plot` map helpers (cartopy optional); `plot_hazard_map` can fade
  sites with large relative uncertainty.
- Documentation site with tutorials, and example scripts in `scripts/`
  replacing the Jupyter notebooks.

### Fixed

- `prepare` (and therefore `calc_geoelectric_field`) now raises an actionable
  error when the record is shorter than twice the pad instead of silently
  returning an empty result.
- `SiteCollection.convolve_fft` and `TelluricResponse.calc_voltages` reject
  NaN magnetic-field input with guidance instead of silently producing NaN
  everywhere; `convolve_fft` processes sites in memory-bounded blocks.
- `DTIR.calculate(periods=..., Z=...)` works as documented and tolerates
  sites without impedance variances or component-specific missing variances;
  the data-space path uses a pseudo-inverse. Equal-horizon DTIRs share their
  regularization matrix/pseudo-inverse, removing repeated cubic-cost setup in
  multi-site nowcasts.
- Resumable scans fingerprint their scientific configuration and refuse to
  combine incompatible inputs/options; checkpoints and magnetic archive
  updates are written atomically. Scan outputs carry stable `line_id` and
  `transformer_id` coordinates. Histogram-sketch overflow is retained and
  signaled instead of silently biasing approximate quantiles. The checkpoint
  schema and quantile-sketch layout are part of the fingerprint, preventing a
  package upgrade from mixing incompatible reducer state.
- The nowcast CLI tracks consumed magnetic input independently of finalized
  output, removes inclusive archive-boundary duplicates, and bounds startup
  history with `--startup-window`; it also reads the last durable CSV
  timestamp after a process restart. This prevents repeated warmup/output
  samples and avoids loading an entire archive on every process start.
- Invalid MT periods/shapes, non-positive impedance variances, unsafe cache
  paths, malformed line geometries, and non-positive/disconnected network
  resistances now fail early with actionable errors instead of reaching a
  spline/linear solve or silently contaminating a result.
- Downloaded MT, transmission-line, and magnetic cache files are replaced
  atomically. Transmission-line GeoJSON records the service URL, query,
  bounding box, and UTC retrieval time needed to identify the source dataset.
- `scan` builds the voltage kernel once instead of per chunk; `storm_scan`
  skips (with a warning) catalog windows outside the magnetic record;
  exceedance collection warns when a threshold is set too low.
- NIMS system-ID parsing recognizes backbone ("B") units; experimental-unit
  notice is a warning, not a print.
- INTERMAGNET GIN requests are chunked to 92 days of minute data (1 day of
  second data) and halve adaptively on connection resets: the GIN drops
  responses larger than ~10 MB mid-transfer regardless of its documented
  366-day request limit, which made multi-month downloads fail.
- GIN client-error responses (4xx) fail fast with the service's message
  instead of retrying with smaller chunks; observatory downloads
  that return an all-NaN payload (levels the service does not actually hold)
  are no longer stored in the archive.
- `leave_one_out` band coherence uses enough Welch segments to be meaningful
  on short windows (a single segment is identically 1).
- `spud` bundle resolution, INTERMAGNET table refresh, pathlib waveform IO,
  `calc_resistivity` naming (deprecated misspelled alias retained).

### Changed

- Optional arguments are keyword-only across the public API. Calls that
  passed them positionally must name them, e.g.
  `return_level(data, 31, return_period=100)`.
- Accessing `bezpy.data` without the optional dependencies raises an
  ImportError with the install command (previously `bezpy.data` was `None`).
- Default methods: SECS fitting stays `method="lstsq"`; impedance band edges
  use `extrapolate="asymptotic"` (`"zeros"` restores the old behavior).
