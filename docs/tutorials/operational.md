# Operational mode: real-time E and V

`calc_geoelectric_field` and `scan` use FFT convolution, which needs padding
on both sides of the analysis window, including samples from the future. They
cannot keep up with a live data feed.

`bezpy.pipeline.Nowcast` computes E as data arrives. It uses:

- `bezpy.mt.impulse.DTIR`, a time-domain impulse response for each site's
  impedance, in place of the FFT;
- `SECSInterpolator.transfer_matrix`, a fixed matrix that maps observatory B
  to B at each site.

Each call to `update(new_b)` adds the new samples to a rolling buffer and
returns E (and V, if lines are given) for the samples that are now final.

## Building one

```python
import bezpy
from bezpy.mag import SECSInterpolator

sites = bezpy.data.load_mt_sites(bbox=(-110, 35, -100, 45), min_rating=3)
lines = [...]  # optional TransmissionLines

nowcast = bezpy.pipeline.Nowcast(
    sites, SECSInterpolator(), dt=60., lines=lines)
```

The impulse-response length is set from the sites' period band by default
(`nmin="auto"`, `nmax="auto"`): `nmax` covers about twice the longest period
and `nmin` about a tenth of the shortest. For a 900–18,000 s band at
`dt=60`, that gives `nmax=601` and `nmin=-2`, so
`warmup_samples = 2 * max(nmax, |nmin|) + 1 = 1203` samples, about 20 hours.

## Feeding it

```python
result = nowcast.update(new_b)   # accepts the same input as SECSInterpolator.fit
if result.sizes["time"]:
    save(result)                 # your own function; Ex, Ey [, V] for new samples
```

A polling loop that reads from the bezpy archive:

```python
import time

last_input_time = None
while True:
    bezpy.data.update_observatory("BOU")
    b_obs = bezpy.data.load_observatory_group(
        ["BOU", "FRD", "TUC"], start=last_input_time
    )
    if last_input_time is not None:
        # Archive intervals are inclusive; Nowcast must receive each sample once.
        b_obs = b_obs.isel(time=b_obs.time > last_input_time)
    if b_obs.sizes["time"]:
        result = nowcast.update(b_obs)
        # Track consumed input even during the start-up period with no output.
        last_input_time = b_obs.time.values[-1]
        if result.sizes["time"]:
            save(result)
    time.sleep(60)
```

The `bezpy nowcast` command runs this loop for you (see [CLI](#cli)).

## Latency

Latency does not depend on how often you call `update`. It has two parts:

- **Warm-up.** No output appears until `nowcast.warmup_samples` samples have
  arrived. This is longer than `nmax` because `DTIR.convolve` centers its
  output (`mode="same"`). In the example above it is about 20 hours.
- **Steady-state delay.** The impulse response uses a short look-ahead of
  `|nmin|` samples (Kelbert et al., 2017), so each sample becomes final
  `|nmin|` samples after it arrives: 2 minutes in the example above.

## Accuracy

- **Periods near the Nyquist limit** of `dt` alias, and no tuning of
  `decay_factor` or `Q_choice` fixes that. If `Nowcast` warns about it,
  restrict the periods passed to DTIR (`dtirs=`) or use a smaller `dt`.
- **Broadband versus narrowband B.** Compared with
  `calc_geoelectric_field`, DTIR has about 5% relative RMS error for a
  synthetic signal with 15 tones, but 10–50% when the same band is driven by
  only one or two tones. Storm-time B is broadband, so real use is closer to
  the first case.

The `bezpy.pipeline.Nowcast` docstring has the full measurements.

## Despiking

`Nowcast` has no `despike_obs=` option, because despiking uses a centered
window that needs future samples. If you need it, run `bezpy.mag.despike` on
each chunk before calling `update`.

## CLI

```bash
bezpy nowcast --obs BOU FRD TUC --bbox -110 35 -100 45 \
    --dt 60 --out live.csv --poll-interval 60
```

Each poll appends the newly final rows to a CSV with columns
`time, <site>_Ex, <site>_Ey, ...`.

- `--once` runs one poll and exits, for use from cron or a systemd timer.
- On startup the command loads the last three days of archived data to warm
  up the impulse response. Use `--startup-window` if your impedance band
  needs a longer warm-up.
- After a restart, rows already in the output CSV are not written again.

The CLI writes a CSV and nothing else. To feed a dashboard or database, use
`Nowcast` directly.
