# Line voltages via kernels

A line voltage is a weighted sum of the electric fields at nearby MT sites.
The weights depend only on the line geometry and site locations, so bezpy
computes them once as a sparse matrix and applies it to every time step. The
weights can also be combined with the site impedances, which gives voltages
directly from B.

## Get lines

```python
import bezpy

lines = bezpy.data.download_transmission_lines(
    bbox=(-110, 35, -100, 45), min_voltage=345)          # HIFLD, cached
lines = bezpy.tl.filter_bbox(lines, (-108, 36, -102, 44))  # tighten the region
```

## Level 1: E → V, all lines at once

`b_obs` and `sites` are loaded as in [One storm, B to E](storm-to-e.md).

```python
e = bezpy.calc_geoelectric_field(b_obs, sites,
                                 window=("2024-05-10", "2024-05-12"))
v = bezpy.calc_voltages(lines, e)      # (time, line) volts, one sparse matmul
```

This gives the same result as calling `TransmissionLine.calc_voltages` on
each line, about 20 times faster for hundreds of lines. Lines outside the MT
site coverage are NaN.

## Level 2: B → V, no E-field intermediate

Per-line telluric response functions τᴺ(ω), τᴱ(ω) (Kelbert & Lucas, 2020)
fold the impedances into the length vectors, so one inverse FFT per line
gives voltages directly from the magnetic field:

```python
from bezpy.tl.kernels import TelluricResponse
import numpy as np

tr = TelluricResponse.from_lines(
    lines, sites, how="delaunay",
    periods=np.logspace(np.log10(7), np.log10(30000), 31),  # MT-native grid
    resample_km=1.0,               # densify the quadrature at build time
    extrapolate="asymptotic",      # physical band-edge continuation
)
# mag_x, mag_y: northward/eastward B in nT, shape (ntimes,), e.g. one
# observatory's prepared record: b["Bx"].sel(obs="BOU").values
V = tr.calc_voltages(mag_x, mag_y, dt=60)     # (ntimes, nlines) volts
```

τ on the FFT grid is cached between chunks of equal length, so a
multi-decade scan builds it only once.

## Saving τ

A response built on a fixed period grid is small and self-contained. Once
saved, it computes voltages without the line geometry or MT sites:

```python
tr.to_netcdf("tau.nc")
tr2 = TelluricResponse.from_netcdf("tau.nc")
V = tr2.calc_voltages(mag_x, mag_y, dt=60)
```

## Exactness

With `periods=None`, τ is evaluated on each run's own FFT grid and matches
computing E first and then integrating it, to rounding error
(`tests/test_kernels.py`). With a fixed period grid, the only difference is
how finely τ is sampled in period, which is also how the published response
functions were made.
