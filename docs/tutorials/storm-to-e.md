# One storm, B to E

Compute geoelectric fields at MT sites for a single storm — the May 2024
(Gannon) storm, starting from an empty data cache.

!!! note
    This tutorial downloads real data into the bezpy cache on first run: a few
    MB of observatory minute data, EarthScope's EMTF site catalog, and the
    ~340 MT transfer functions in the region (about 40 MB, a minute or two).

## 1. Get the inputs

```python
import bezpy

# Observatory magnetic fields around the storm (±2 days for context)
for code in ["BOU", "FRD", "TUC", "NEW", "FRN"]:
    bezpy.data.download_observatory(code, "2024-05-08", "2024-05-14")
b_obs = bezpy.data.load_observatory_group(["BOU", "FRD", "TUC", "NEW", "FRN"],
                                          "2024-05-08", "2024-05-14")

# Search and download the region's EarthScope EMTF transfer functions.
bezpy.data.download_mt_search(bbox=(-110, 35, -100, 45), min_rating=3)
sites = bezpy.data.load_mt_sites(bbox=(-110, 35, -100, 45), min_rating=3)
```

## 2. One call

`bezpy.calc_geoelectric_field` runs the full chain — prepare (detrend, taper,
pad), SECS-interpolate B onto each site, batched FFT convolution with each
site's impedance, trim the pad:

```python
e = bezpy.calc_geoelectric_field(
    b_obs, sites,
    interp="secs",                            # each site sees its local field
    window=("2024-05-10", "2024-05-12"),      # the storm; pad added/removed
)
print(e)          # Ex, Ey (time, site) in mV/km, lat/lon coordinates
```

## 3. Or step by step

The one-call form is a composition of pieces you can run (and swap)
yourself:

```python
b = bezpy.mag.prepare(b_obs, window=("2024-05-10", "2024-05-12"),
                      pad="auto", detrend="linear", taper="tukey",
                      gaps="mask")

interp = bezpy.mag.SECSInterpolator(grid="auto")
interp.fit(b)
b_sites = interp.predict(sites)               # Bx, By, Bz at the MT sites

from bezpy.mt.site import SiteCollection
ex, ey = SiteCollection(sites).convolve_fft(
    b_sites["Bx"].values, b_sites["By"].values,
    dt=b.attrs["dt_seconds"])
# ex, ey are (site, time) arrays that still include the pad samples.
```

## 4. Look at it

```python
import matplotlib.pyplot as plt

peak = int(abs(e["Ex"]).mean("site").argmax())     # storm peak sample
fig, ax = plt.subplots()
bezpy.plot.plot_vectors(
    ax,
    latlons=list(zip(e["latitude"].values, e["longitude"].values)),
    vectors=list(zip(e["Ex"].values[peak], e["Ey"].values[peak])),
    scale="log")
plt.show()
```

## Notes

- **Gaps**: with `gaps="mask"` (default), missing observatory samples are
  excluded from the SECS fit sample-by-sample. Nothing is interpolated, no
  observatory is dropped.
- **Regularization**: tune `epsilon` on your own network with
  `interp.loo_score(b, epsilon=...)`.
- **Noisy or gappy networks**: `SECSInterpolator(method="kalman", tau=...)`
  couples time steps with a Kalman filter/smoother. It helps substantially
  on heavily corrupted synthetic networks but by under 1% on real storms
  with this five-observatory network, and `robust="huber"` made real storms
  worse; see [SECS fitting method](../validation.md#secs-fitting-method-method-robust).
- **Uncertainty**: `interp.predict(latlons, return_var=True)` adds
  `Bx_var`/`By_var`/`Bz_var`, propagated from the fit's posterior
  covariance.
- **Band edges**: impedances are continued past the measured band with the
  physical half-space asymptote by default (`extrapolate="asymptotic"`);
  pass `extrapolate="zeros"` for the legacy hard band-stop (see
  [validation results](../validation.md)).
