# Network GIC: line voltages to transformer amperes

Line voltages drive currents through the power network. NERC TPL-007
assessments need the current through each transformer neutral, which comes
from solving the DC-equivalent network of transmission lines, transformer
windings, and substation grounding (Lehtinen & Pirjola, 1985).

`bezpy.tl.network.Network` solves this network. `gic_matrix` combines the
network with the line-voltage kernel into a single matrix that maps site
electric fields to transformer currents, built once and applied to every
time step.

## The benchmark

bezpy ships the Horton et al. (2012) EPRI 21-bus GIC test system, a standard benchmark
for GIC software, as package data:

```python
import bezpy
from bezpy.tl.network import Network

net = Network.epri21_benchmark()
print(net)  # Network(8 substations, 15 transformers, 15 branches)
```

A `Network` is three things: **substations** (a grounding resistance to
remote earth), **transformers** (grounded winding(s) connecting a bus to
its substation — `"wye-wye"`, `"gsu"`, or `"auto"`; an ungrounded winding is
just `r_hi=None`/`r_lo=None`), and **branches** (transmission lines,
bus-to-bus, carrying the induced EMF). Build your own the same way:

```python
substations = [{"id": "SUB1", "resistance": 0.5}]     # Ohms to remote earth
transformers = [{"id": "T1", "type": "gsu", "hi_bus": "BUS1", "lo_bus": "GEN1",
                 "substation": "SUB1", "r_hi": 0.2, "r_lo": None}]  # delta LV: no path
branches = [{"id": "LINE1", "from_bus": "BUS1", "to_bus": "BUS2", "resistance": 3.5}]
net = Network(substations, transformers, branches)
net.to_json("my_network.json")           # Network.from_json(...) to reload
```

## Solving directly

Given the voltage driving each branch (from `calc_voltages`, or your own),
`solve` returns node voltages. `neutral_currents` turns those into the
current flowing to ground through each transformer. That is the sum of both
grounded windings, or only the common winding for an autotransformer, since
its series winding has no path to ground:

```python
import numpy as np

line_v = np.zeros(len(net.branches))     # volts, aligned with net.branches
node_v = net.solve(line_v)
neutral = net.neutral_currents(node_v)   # (ntransformers,) Amps
winding = net.winding_currents(node_v)   # {(transformer_id, "hi"/"lo"/...): current}
```

## The kernel: E straight to transformer amperes

In a hazard study the branch voltages come from E at the MT sites.
`gic_matrix` combines the line-voltage weights with the network solve, so
one matrix maps site E to transformer currents:

```python
from bezpy.tl.network import apply_gic_matrix, gic_matrix

# Each network branch is matched to a TransmissionLine by
# line.metadata["id"] == branch["id"]; build lines with that in mind:
lines = [bezpy.tl.TransmissionLine(geometry, metadata={"id": branch["id"]})
         for branch, geometry in zip(net.branches, line_geometries)]

K, valid = gic_matrix(net, lines, n_sites=len(sites), how="delaunay")
e = bezpy.calc_geoelectric_field(b_obs, sites, window=("2024-05-10", "2024-05-12"))
E = np.stack([e["Ex"].values, e["Ey"].values], axis=-1)
I = apply_gic_matrix(E, K, valid)        # (ntimes, ntransformers) Amps
```

Building `K` takes one sparse solve of the network. After that, each chunk
of data is a single matrix multiply.

## In the continuous scan

Passing `network=` to `scan` adds transformer currents to the output
alongside E and V: `I_max`, `I_max_time`, and, if requested, quantiles and
exceedances, with one row per transformer:

```python
result = bezpy.pipeline.scan(b_obs, sites, lines=lines, network=net,
                             chunk="1Y", reduce=("max", "exceedances"),
                             threshold={"E": 100., "V": 5000., "I": 50.})
```

`network=` requires `lines=` (GIC is driven by the same line-integrated E),
and every network branch must have a matching line by `metadata["id"]`.

## Effective GIC (TPL-007)

For a two-winding transformer, the thermally-relevant combination of hi-
and low-side current is `|a * I_high + b * I_low|`:

```python
from bezpy.tl.network import effective_gic

i_hi = winding[("T1", "hi")]
i_lo = winding[("T1", "lo")]
i_eff = effective_gic(i_hi, i_lo)   # a=b=1 by default; override per TPL-007 turns ratio
```

## Validation

The benchmark topology and the solver are checked against the PowerWorld
results published with `lanl-ansi/PowerModelsGMD.jl` for the same test
system. bezpy reports the total current of the single-line equivalent, which
is three times the per-phase value most tools report; see
[Network GIC](../validation.md#network-gic-bezpytlnetwork) in the validation
results.

**Out of scope**: transformer thermal models, harmonics, reactive power
loss, and AC load flow. bezpy provides the network format, the solver, and
the benchmark, but no utility network data, which is generally proprietary.
