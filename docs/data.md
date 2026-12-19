# Getting data

`bezpy.data` downloads and caches the three inputs a geoelectric hazard
calculation needs: geomagnetic observatory data, magnetotelluric (MT)
transfer functions, and transmission-line geometries. It requires the `data`
extra:

```bash
pip install "bezpy[data]"
```

The cache defaults to a per-user directory (chosen by
[pooch](https://www.fatiando.org/pooch/)). Override it with the
`BEZPY_DATA_DIR` environment variable or `bezpy.data.set_cache_dir(...)`.

## Magnetic-field data

Observatory data can come from several services:

| `source=` | Service | Notes |
| --- | --- | --- |
| `"usgs"` / `"nrcan"` | USGS geomagnetism web service | USGS observatories and relayed NRCan observatories; chosen automatically by observatory code |
| `"intermagnet"` | INTERMAGNET GIN | the global network of ~150 observatories |
| `"wdc"` | BGS World Data Centre (`wdcapi.bgs.ac.uk`) | definitive minute and hourly data reaching back before the real-time services, e.g. Kakioka hourly from the 1950s (`sampling_period=3600`) |

Data are stored as CF-style netCDF, one file per observatory per year, in a
layout that records both the source and the data-quality level:

```
<cache>/magnetic/<source>/<level>/<CODE>/<CODE>_<YEAR>.nc
```

Levels run from `variation` (real-time) through `provisional` and
`quasi-definitive` to `definitive` (baseline-corrected, published a year or
more later). Each level is kept in its own files, so downloading definitive
data never overwrites the real-time series. When loading, the levels are
merged into one best-available series: the higher level wins where both
exist and lower levels fill its gaps.

```python
import bezpy.data

# Real-time data for a storm interval (level="variation" by default).
bezpy.data.download_observatory("BOU", "2024-05-10", "2024-05-12")

# Top the real-time archive up to the present.
bezpy.data.update_observatory("BOU")

# Definitive data is stored alongside the real-time series.
bezpy.data.download_observatory("BOU", "2024-05-10", "2024-05-12",
                                level="definitive")

# Observatories outside the USGS network via INTERMAGNET.
bezpy.data.download_observatory("ESK", "2024-05-10", "2024-05-12",
                                source="intermagnet", level="definitive")

# Load the merged best-available series (xarray.Dataset) or one level.
ds = bezpy.data.load_observatory("BOU")
definitive = bezpy.data.load_observatory("BOU", level="definitive")
df = bezpy.data.load_observatory("BOU", as_dataframe=True)

# Let real-time data take precedence, e.g. to keep points that definitive
# processing removed.
raw_first = bezpy.data.load_observatory("BOU", prefer="variation")

# Several observatories on one time axis, as the pipeline expects.
b_obs = bezpy.data.load_observatory_group(["BOU", "FRD"],
                                          "2024-05-10", "2024-05-12")

# What is in the archive, by source, level, and year.
print(bezpy.data.observatory_inventory(detailed=True))

# Convert IAGA-2002 files you already have into the archive.
bezpy.data.ingest_iaga("bou20240510.min", level="definitive")
```

Geomagnetic activity indices (Dst from OMNI2, Kp from GFZ Potsdam) are
available with `bezpy.data.fetch_index("dst", "1985", "2015")`; see
[Storm catalogs](tutorials/storm-catalog.md).

## Magnetotelluric transfer functions

EMTF XML transfer functions from the EarthScope EMTF archive (formerly the IRIS
SPUD database, which was retired in 2026) are stored by survey:

```
<cache>/mt/<survey>/<CODE>.xml
```

```python
# Search EarthScope's catalog by region, survey, or quality rating and
# download every match.
catalog = bezpy.data.search_mt(bbox=(128, 30, 146, 46))   # west, south, east, north
bezpy.data.download_mt_search(survey="JMA")

# Or download one transfer function by its EMTF product id (the product_id
# column of search_mt, or the ProductId shown on the EarthScope EMTF portal),
# a direct EMTF XML URL, or add files you already have.
bezpy.data.download_mt_earthscope("USArray.WVO55.2016")
bezpy.data.download_mt(bezpy.data.mt.emtf_xml_url("USArray.WVO55.2016"))
bezpy.data.ingest_mt_xml("TEST01.xml")

# List and load cached sites (as bezpy.mt.Site3d objects).
print(bezpy.data.mt_inventory())
site = bezpy.data.load_mt_site("WVO55")
sites = bezpy.data.load_mt_sites(bbox=(-110, 35, -100, 45), min_rating=4)
```

The files come from EarthScope's public archive
(`https://data.earthscope.org/archive/seismology/products/emtf/surveys/<year>/MT_TF_<ProductId>/`)
and the search uses the site catalog behind the
[EarthScope EMTF portal](https://data.earthscope.org/app/products/portal/emtf),
which `search_mt` downloads once and caches (`refresh=True` updates it).
Old IRIS SPUD page ids and `ds.iris.edu/spud` URLs no longer resolve anywhere;
`download_mt_spud` now raises `SpudRetiredError` explaining how to switch to
product ids.

Datasets archived on Zenodo can be downloaded by record id and filename. The
repository checksum is verified before the file is cached:

```python
archive = bezpy.data.download_zenodo_file(15107366, "Impedance.zip")
china_sites = bezpy.mt.read_zfile_archive(archive)
```

Other formats are read directly by `bezpy.mt`: `read_xml` (EMTF XML),
`read_edi`, `read_zfile`, and `read_gridded_impedance` (ModEM-format gridded
products; see [Gridded impedance](tutorials/gridded-impedance.md)).

## Transmission-line geometries

High-voltage line geometries are downloaded from a public ArcGIS feature
service derived from the HIFLD Electric Power Transmission Lines dataset,
cached as GeoJSON, and returned as `bezpy.tl.TransmissionLine` objects.
ArcGIS services are re-hosted from time to time; pass `url=` to use a
different layer.

```python
lines = bezpy.data.download_transmission_lines(
    bbox=(-110, 35, -100, 45),   # west, south, east, north
    min_voltage=345,             # kV
)
lines = bezpy.data.load_transmission_lines()   # from the cache
```
