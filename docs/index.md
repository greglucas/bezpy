# bezpy

**bezpy** analyzes the chain from geomagnetic field variations (**B**) through
Earth conductivity (impedance, **Z**) to geoelectric fields (**E**) and the
voltages they induce on power transmission lines — the quantities behind
geomagnetically induced current (GIC) hazard studies.

The package covers the full workflow:

1. **Get the data** (`bezpy.data`, see [Getting data](data.md)): observatory
   magnetic fields (USGS, INTERMAGNET, BGS World Data Centre), MT transfer
   functions from the EarthScope EMTF archive, transmission-line geometries, and Dst/Kp
   indices.
2. **Prepare it** (`bezpy.mag`): combine observatories onto one time axis,
   detrend, taper, pad, and remove instrument spikes.
3. **Interpolate B** (`bezpy.mag.SECSInterpolator`): spherical elementary
   current systems carry the observatory field to any location, with missing
   samples masked rather than interpolated over.
4. **Compute E, V, and I** (`bezpy.mt`, `bezpy.tl`): convolve B with each
   site's impedance (EMTF XML, EDI, Z-file, or gridded products); integrate
   E along transmission lines, either directly or through precomputed
   voltage kernels and telluric response functions; solve the DC network
   (`bezpy.tl.network.Network`) for GIC through each transformer neutral.
5. **Scan and catalog** (`bezpy.pipeline`, `bezpy.storms`): process decades of
   data in chunks with streaming reducers (optionally in parallel across
   processes), or scan explicit storm windows; catalog events by threshold
   exceedance; add a network for a per-transformer GIC reducer alongside E/V.
6. **Hazard statistics** (`bezpy.stats`): return levels with confidence
   intervals — GPD tail fits by default, the published lognormal method by
   name.
7. **Validate** (`bezpy.validation`): leave-one-out observatory skill and a
   synthetic-truth benchmark used to choose the default methods (see
   [Validation results](validation.md)).

## Install

```bash
pip install bezpy
```

Optional features live behind extras so the base install stays lightweight:

| Extra | Enables |
| --- | --- |
| `data` | downloading, caching, and storing input data (`bezpy.data`) |
| `secs` | SECS interpolation of observatory fields (pysecs) |
| `plotting` | matplotlib plotting helpers (`bezpy.plot`, apparent resistivity) |
| `waveforms` | reading/writing downloaded waveforms to HDF5 |
| `iris` | downloading raw waveforms from IRIS/EarthScope (ObsPy) |

```bash
pip install "bezpy[data,secs,plotting]"
```

## Quick example

The geoelectric field at a site is the magnetic field convolved with the
site's impedance. This runs offline, using one of the bundled 1-D
conductivity models (`bezpy.mt.list_1d_sites()`):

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
```

For real observatory and MT data, start with [Getting data](data.md) and
then [One storm, B to E](tutorials/storm-to-e.md). Read
[Units and conventions](conventions.md) before mixing bezpy output with
other code.
