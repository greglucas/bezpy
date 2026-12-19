# bezpy

[![PyPI](https://img.shields.io/pypi/v/bezpy)](https://pypi.org/project/bezpy/)
[![CI](https://github.com/greglucas/bezpy/actions/workflows/ci.yml/badge.svg)](https://github.com/greglucas/bezpy/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/115665136.svg)](https://zenodo.org/badge/latestdoi/115665136)

bezpy computes geoelectric fields (**E**) from geomagnetic field
variations (**B**) and magnetotelluric impedances (**Z**), and the voltages
and geomagnetically induced currents (GIC) those fields drive in power
transmission networks.

**Documentation:** <https://greglucas.github.io/bezpy/>

## Install

```bash
pip install bezpy
```

bezpy requires Python 3.12 or newer. Optional features are installed as
extras:

| Extra | Enables |
| --- | --- |
| `data` | downloading and caching observatory, MT, and transmission-line data (`bezpy.data`) |
| `secs` | interpolating observatory fields with spherical elementary current systems (`bezpy.mag.SECSInterpolator`) |
| `plotting` | matplotlib plotting helpers |
| `waveforms` | reading and writing MT waveforms in HDF5 |
| `iris` | downloading raw MT waveforms from EarthScope with ObsPy |

Most workflows want `pip install "bezpy[data,secs,plotting]"`.

## Quick example

The geoelectric field at a site is the magnetic field convolved with the
site's impedance. This example uses one of the 1-D conductivity models that
ship with bezpy (`bezpy.mt.list_1d_sites()`), so it runs without
downloading anything:

```python
import numpy as np
import bezpy

site = bezpy.mt.get_1d_site("CP-1")

# Two days of synthetic 1-minute magnetic field data, in nT
rng = np.random.default_rng(0)
t = np.arange(2 * 1440)
bx = 200 * np.sin(2 * np.pi * t / 180) + rng.normal(0, 5, t.size)
by = 100 * np.cos(2 * np.pi * t / 600) + rng.normal(0, 5, t.size)

ex, ey = site.convolve_fft(bx, by, dt=60)   # mV/km
print(f"peak |E| = {np.hypot(ex, ey).max():.1f} mV/km")
```

With real data, the same calculation across a whole MT survey for one storm
looks like this (requires the `data` and `secs` extras and downloads a few
MB):

```python
import bezpy

obs = ["BOU", "FRD", "TUC", "NEW", "FRN"]
for code in obs:
    bezpy.data.download_observatory(code, "2024-05-08", "2024-05-14")
b_obs = bezpy.data.load_observatory_group(obs, "2024-05-08", "2024-05-14")

bezpy.data.download_mt_search(bbox=(-110, 35, -100, 45), min_rating=3)
sites = bezpy.data.load_mt_sites(bbox=(-110, 35, -100, 45), min_rating=3)

e = bezpy.calc_geoelectric_field(b_obs, sites,
                                 window=("2024-05-10", "2024-05-12"))
print(e)   # xarray Dataset: Ex, Ey (time, site) in mV/km
```

## What's in the package

| Module | Purpose |
| --- | --- |
| `bezpy.data` | download and cache observatory B (USGS, INTERMAGNET, BGS WDC), EarthScope EMTF transfer functions, transmission-line geometries, and Dst/Kp indices |
| `bezpy.mag` | combine, detrend, taper, and despike observatory records; SECS interpolation between observatories |
| `bezpy.mt` | MT sites: EMTF XML, EDI, Z-file, and gridded (ModEM) readers; impedance interpolation; B→E convolution; time-domain impulse responses |
| `bezpy.tl` | transmission lines, line voltages, precomputed voltage kernels and telluric response functions, and DC network GIC solves |
| `bezpy.pipeline` | single-storm calculations, chunked multi-decade scans, and a causal real-time nowcast |
| `bezpy.storms`, `bezpy.stats` | storm and event catalogs; return levels with confidence intervals |
| `bezpy.tpl007` | NERC TPL-007 alpha/beta factors and peak fields from measured impedances |

The [tutorials](https://greglucas.github.io/bezpy/) walk through each
workflow. [Units and conventions](https://greglucas.github.io/bezpy/conventions/)
is worth reading before combining bezpy output with other code, and the
[validation page](https://greglucas.github.io/bezpy/validation/) records the
comparisons behind the default methods.

A `bezpy` command-line tool wraps the download, scan, and nowcast workflows;
run `bezpy --help`. The [scripts/](https://github.com/greglucas/bezpy/tree/main/scripts) directory has complete example
scripts.

## Upgrading

- **From 0.1**: version 0.5.0 changed some numerical results, including
  Delaunay line-voltage weights and the default handling of impedances
  outside the measured period band.
- **From 0.5**: MT transfer functions now come from EarthScope's EMTF archive
  because IRIS SPUD was retired. `search_mt` results identify sites by
  `product_id` instead of `spud_id`.

Read the [changelog](https://github.com/greglucas/bezpy/blob/main/CHANGELOG.md)
before comparing against results computed with older versions.

## Citing bezpy

If you use bezpy, please cite the papers relevant to your work. The main
reference for the hazard workflow is:

> Lucas, G. M., Love, J. J., Kelbert, A., Bedrosian, P. A., & Rigler, E. J.
> (2020). A 100-year geoelectric hazard analysis for the U.S. high-voltage
> power grid. *Space Weather*, 18, e2019SW002329.
> <https://doi.org/10.1029/2019SW002329>

Other method papers:

- Geoelectric hazard maps: Love, J. J., Lucas, G. M., Kelbert, A., &
  Bedrosian, P. A. (2018). Geoelectric hazard maps for the Mid-Atlantic
  United States: 100 year extreme values and the 1989 magnetic storm.
  *Geophysical Research Letters*, 45(1), 5–14.
  <https://doi.org/10.1002/2017GL076042>
- Transmission-line voltages: Lucas, G. M., Love, J. J., & Kelbert, A.
  (2018). Calculation of voltages in electric power transmission lines
  during historic geomagnetic storms: An investigation using realistic earth
  impedances. *Space Weather*, 16, 185–195.
  <https://doi.org/10.1002/2017SW001779>
- Telluric response functions: Kelbert, A., & Lucas, G. M. (2020). Modified
  GIC estimation using 3-D Earth conductivity. *Space Weather*, 18,
  e2020SW002467. <https://doi.org/10.1029/2020SW002467>
- Time-domain impulse responses (DTIR): Kelbert, A., Balch, C. C., Pulkkinen,
  A., Egbert, G. D., Love, J. J., Rigler, E. J., & Fujii, I. (2017).
  Methodology for time-domain estimation of storm time geoelectric fields
  using the 3-D magnetotelluric response tensors. *Space Weather*, 15,
  874–894. <https://doi.org/10.1002/2017SW001594>
- EMTF transfer functions: Kelbert, A., Egbert, G. D., & Schultz, A. (2011).
  IRIS DMC Data Services Products: EMTF, The Magnetotelluric Transfer
  Functions. <https://doi.org/10.17611/DP/EMTF.1>

[Reproducing publications](https://greglucas.github.io/bezpy/reproducibility/)
lists further studies and the settings needed to compare against them.

## Contributing

Bug reports and questions go to the
[issue tracker](https://github.com/greglucas/bezpy/issues). For development
setup and the expectations for changes that affect numerical results, see
[CONTRIBUTING.md](https://github.com/greglucas/bezpy/blob/main/CONTRIBUTING.md).

## License

MIT; see [LICENSE](https://github.com/greglucas/bezpy/blob/main/LICENSE).

## Links

- [USGS Geomagnetism Program](https://geomag.usgs.gov/)
- [Real-time geoelectric field maps computed with bezpy](https://swx-trec.com/geoelectric)
