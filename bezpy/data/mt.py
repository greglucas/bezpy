"""Download, store, and load magnetotelluric transfer functions (EMTF XML).

Magnetotelluric transfer functions from the EarthScope EMTF archive (formerly
the IRIS SPUD EMTF database) are distributed as EMTF XML files -- the same
format :func:`bezpy.mt.read_xml` already parses. This module fetches those
files and organizes them on disk by *survey* (the field campaign / deployment
they belong to), which is the natural provenance grouping for MT data::

    <cache>/mt/<survey>/<CODE>.xml

For example::

    mt/USArray_TA/TEST01.xml
    mt/SnakeRiverPlain/SRP12.xml

The survey is read from the XML's ``<Site><Survey>`` element (falling back to
``<Project>`` and then the IRIS network code). Loading a stored site returns a
fully-parsed :class:`bezpy.mt.Site3d`.

Where the data lives
--------------------
IRIS's SPUD service (``ds.iris.edu/spud`` and ``ds.iris.edu/spudservice``) was
retired in 2026 when EarthScope moved its data products to the cloud. The same
transfer functions are now plain files on EarthScope's public data archive,
one directory per transfer function, named by its EMTF *product id*::

    https://data.earthscope.org/archive/seismology/products/emtf/surveys/
        1980/MT_TF_Lithoprobe.FLAT01.1980/Lithoprobe.FLAT01.1980.xml

and can be browsed at https://data.earthscope.org/app/products/portal/emtf.

Discovery
---------
:func:`search_mt` finds transfer functions by region (and survey / quality)
against the archive, and :func:`download_mt_search` downloads the matches --
so a whole region's MT data is one call::

    bezpy.data.download_mt_search(bbox=(128, 30, 146, 46))   # e.g. Japan

:func:`download_mt_earthscope` fetches one known product id, and
:func:`download_mt` any direct EMTF XML URL.
"""

__all__ = [
    "download_mt",
    "download_mt_earthscope",
    "download_mt_spud",
    "download_mt_search",
    "fetch_emtf_index",
    "search_mt",
    "ingest_mt_xml",
    "store_mt_xml",
    "load_mt_site",
    "load_mt_sites",
    "mt_inventory",
    "stored_mt_surveys",
    "mt_survey_of",
    "emtf_xml_url",
    "emtf_archive_path",
    "emtf_portal_url",
    "SpudRetiredError",
]

import json
import re
import warnings
import xml.etree.ElementTree as ET
from urllib.parse import parse_qs, quote, urlparse

import pandas as pd

from ._cache import _atomic_write_text, get_cache_dir
from ._http import http_get

# EarthScope EMTF archive (the successor to IRIS SPUD). Each transfer function
# is a directory named ``MT_TF_<ProductId>`` under a year directory, holding
# ``<ProductId>.xml`` (plus .json/.edi renderings and a plot):
#
#   <archive>/<year>/MT_TF_<ProductId>/<ProductId>.xml
#
# <year> is the last year in the product id (MAGIC.P001.2015-2016 -> 2016,
# USGS-GMEG.2016.CP06 -> 2016). The archive is public (no login needed).
_EMTF_ARCHIVE_URL = "https://data.earthscope.org/archive/seismology/products/emtf/surveys"
_EMTF_PORTAL_URL = "https://data.earthscope.org/app/products/portal/emtf"
# The portal's site catalog: catalog/emtf/index.json lists the years, and each
# year's entries (path, location, survey, quality) are in <year>/surveys.json.
_EMTF_CATALOG_URL = "https://data.earthscope.org/app/products/portal/catalog/emtf"
_PRODUCT_DIR_PREFIX = "MT_TF_"
# A year is a standalone dot/dash-separated token, so site codes such as
# "MD1920" are not mistaken for one.
_YEAR_RE = re.compile(r"(?<![0-9A-Za-z])(?:19|20)\d{2}(?![0-9A-Za-z])")
_DATA_SUFFIXES = (".xml", ".json", ".edi", ".png", ".zip")

_SPUD_RETIRED_MESSAGE = (
    "IRIS SPUD (ds.iris.edu/spud and ds.iris.edu/spudservice) was retired in "
    "2026 when EarthScope moved its data products to the cloud, and its numeric "
    "page/data ids have no equivalent on the new archive. Download by EMTF "
    "product id instead, e.g. bezpy.data.download_mt_earthscope("
    "'USArray.WVO55.2016'), or find transfer functions with "
    "bezpy.data.search_mt() / bezpy.data.download_mt_search(). Product ids are "
    f"listed at {_EMTF_PORTAL_URL}."
)


class SpudRetiredError(RuntimeError):
    """Raised for IRIS SPUD ids/URLs, which no longer resolve anywhere."""


def _split_product(ref):
    """Normalize a transfer-function reference to ``(year_dir, product_id)``.

    Accepts a bare product id (``Lithoprobe.FLAT01.1980``), an archive directory
    name (``MT_TF_Lithoprobe.FLAT01.1980``), an archive path
    (``1980/MT_TF_Lithoprobe.FLAT01.1980``), an archive file URL, or a portal
    item URL (``.../emtf_item.html?p=1980%2FMT_TF_...``). ``year_dir`` is None
    when the reference does not say.
    """
    text = str(ref).strip()
    if "://" in text:
        parsed = urlparse(text)
        query = parse_qs(parsed.query)
        text = query["p"][0] if "p" in query else parsed.path
    parts = [part for part in text.split("/") if part]
    if parts and parts[-1].lower().endswith(_DATA_SUFFIXES) and len(parts) > 1:
        parts = parts[:-1]  # .../MT_TF_<id>/<id>.xml -> .../MT_TF_<id>
    if not parts:
        raise ValueError(f"Not an EMTF product id: {ref!r}")
    index = next(
        (i for i, part in enumerate(parts) if part.startswith(_PRODUCT_DIR_PREFIX)),
        len(parts) - 1,
    )
    name = parts[index]
    product_id = name[len(_PRODUCT_DIR_PREFIX) :] if name.startswith(_PRODUCT_DIR_PREFIX) else name
    if product_id.lower().endswith(".xml"):
        product_id = product_id[:-4]
    if not product_id:
        raise ValueError(f"Not an EMTF product id: {ref!r}")
    year = parts[index - 1] if index > 0 and re.fullmatch(r"\d{4}", parts[index - 1]) else None
    return year, product_id


def _archive_year(product_id):
    """The archive's year directory for a product id (its last year)."""
    years = _YEAR_RE.findall(product_id)
    if not years:
        raise ValueError(
            f"Cannot tell which archive year directory holds {product_id!r}; "
            "pass year=... (see the transfer function's portal page)."
        )
    return years[-1]


def emtf_archive_path(product_id, year=None):
    """Return the archive path ``<year>/MT_TF_<ProductId>`` of a transfer function.

    ``product_id`` may be any reference :func:`download_mt_earthscope` accepts.
    ``year`` overrides the year directory, which is otherwise read from the
    reference or taken as the last year in the product id.
    """
    year_dir, pid = _split_product(product_id)
    year = str(year) if year is not None else (year_dir or _archive_year(pid))
    return f"{year}/{_PRODUCT_DIR_PREFIX}{pid}"


def emtf_xml_url(product_id, year=None):
    """Return the EarthScope archive URL of a transfer function's EMTF XML file."""
    path = emtf_archive_path(product_id, year=year)
    pid = path.split("/", 1)[1][len(_PRODUCT_DIR_PREFIX) :]
    return f"{_EMTF_ARCHIVE_URL}/{path}/{pid}.xml"


def emtf_portal_url(product_id=None, year=None):
    """Return the EarthScope portal page for a transfer function (or the browser).

    With no ``product_id`` this is the searchable EMTF map/table a person would
    open; for programmatic discovery use :func:`search_mt`.
    """
    if product_id is None:
        return _EMTF_PORTAL_URL
    path = emtf_archive_path(product_id, year=year)
    return f"{_EMTF_PORTAL_URL}/emtf_item.html?p={quote(path, safe='')}"


def spud_data_url(data_id):
    """Retired: IRIS SPUD data ids no longer resolve. Raises :class:`SpudRetiredError`."""
    raise SpudRetiredError(_SPUD_RETIRED_MESSAGE)


def spud_bundle_url(bundle_id):
    """Retired: IRIS SPUD bundle ids no longer resolve. Raises :class:`SpudRetiredError`."""
    raise SpudRetiredError(_SPUD_RETIRED_MESSAGE)


def spud_search_url(bbox=None):
    """Deprecated: return the EarthScope EMTF portal (SPUD's replacement).

    The portal has no bounding-box URL parameters; use :func:`search_mt` for
    region searches.
    """
    warnings.warn(
        "spud_search_url is deprecated: IRIS SPUD was retired. Returning the "
        "EarthScope EMTF portal; use bezpy.data.search_mt(bbox=...) for region "
        "searches.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _EMTF_PORTAL_URL


# ----------------------------------------------------------------------------
# XML header parsing + path helpers
# ----------------------------------------------------------------------------
def _text(base, path):
    """Return the text of a child element, or None."""
    if base is None:
        return None
    element = base.find(path)
    return element.text if element is not None else None


def _parse_header(root):
    """Extract the survey/code/location metadata used for filing and inventory."""
    site = root.find("Site")
    if site is None:
        raise ValueError("EMTF XML has no <Site> element; not a valid TF file.")

    # Network code lives in the external metadata URL, e.g. .../EM/TEST01 -> EM.
    network = None
    external = root.find("ExternalUrl")
    url = _text(external, "Url") if external is not None else None
    if url:
        parts = url.rstrip("/").split("/")
        network = parts[-2] if len(parts) >= 2 else None

    loc = site.find("Location")
    quality = site.find("DataQualityNotes")

    def _float(value):
        return float(value) if value not in (None, "") else None

    def _int(value):
        return int(value) if value not in (None, "") else None

    return {
        "code": _text(site, "Id"),
        "survey": _text(site, "Survey") or _text(site, "Project"),
        "project": _text(site, "Project"),
        "network": network,
        "country": _text(site, "Country"),
        "year": _text(site, "YearCollected"),
        "latitude": _float(_text(loc, "Latitude")),
        "longitude": _float(_text(loc, "Longitude")),
        "rating": _int(_text(quality, "Rating")),
        "product_id": _text(root, "ProductId"),
    }


def _in_bbox(longitude, latitude, bbox):
    """True if the point falls inside ``(west, south, east, north)`` degrees."""
    west, south, east, north = bbox
    return west <= longitude <= east and south <= latitude <= north


def _sanitize(name):
    """Make a filesystem-safe survey directory name."""
    cleaned = "".join(c if (c.isalnum() or c in "-._") else "_" for c in str(name))
    # Leading/trailing dots create traversal segments (".", "..") or hidden
    # cache entries; they carry no scientific meaning in a survey/site code.
    return cleaned.strip("._") or "unknown"


def mt_survey_of(xml_text):
    """Return the survey name an EMTF XML string would be filed under."""
    header = _parse_header(ET.fromstring(xml_text.encode("utf-8")))
    return _sanitize(header["survey"] or header["network"] or "unknown")


def _survey_dir(survey, create=True):
    return get_cache_dir(f"mt/{_sanitize(survey)}", create=create)


def _site_path(survey, code):
    return _survey_dir(survey) / f"{_sanitize(code)}.xml"


# ----------------------------------------------------------------------------
# Store / download
# ----------------------------------------------------------------------------
def store_mt_xml(xml_text, survey=None):
    """Store an EMTF XML string in the survey-organized archive.

    Parameters
    ----------
    xml_text : str
        The EMTF XML document.
    survey : str, optional
        Override the survey directory. By default it is read from the XML.

    Returns
    -------
    pathlib.Path
        Where the file was written.
    """
    root = ET.fromstring(xml_text.encode("utf-8"))
    header = _parse_header(root)
    code = header["code"]
    if not code:
        raise ValueError("EMTF XML has no <Site><Id>; cannot determine a code.")

    survey = survey or header["survey"] or header["network"] or "unknown"
    path = _site_path(survey, code)
    _atomic_write_text(path, xml_text)
    return path


def ingest_mt_xml(paths, survey=None):
    """Store existing local EMTF XML files into the archive.

    Returns the list of written paths.
    """
    if isinstance(paths, str):
        paths = [paths]
    written = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            written.append(store_mt_xml(handle.read(), survey=survey))
    return written


def download_mt(url, survey=None, session=None, timeout=60):
    """Download one EMTF XML file from a URL and store it by survey.

    ``url`` may be any direct EMTF-XML URL, such as an EarthScope archive URL
    (see :func:`emtf_xml_url`). To download by EMTF product id instead, use
    :func:`download_mt_earthscope`. Returns the stored path.
    """
    if "ds.iris.edu/spud" in str(url):
        raise SpudRetiredError(_SPUD_RETIRED_MESSAGE)
    response = http_get(url, timeout=timeout, session=session)
    return store_mt_xml(response.text, survey=survey)


def _missing_from_archive(exc):
    """True if an HTTP error means "no such file" on the archive.

    The archive is object storage, which answers a missing key with 403
    AccessDenied rather than 404.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in (403, 404)


def download_mt_earthscope(product_id, survey=None, year=None, session=None, timeout=60):
    """Download an MT transfer function from the EarthScope EMTF archive.

    Parameters
    ----------
    product_id : str
        The EMTF product id, e.g. ``"USArray.WVO55.2016"`` (the ``ProductId``
        in the XML, ``product_id`` in :func:`search_mt` results). An archive
        path (``2016/MT_TF_USArray.WVO55.2016``), archive URL, or portal item
        URL is accepted too.
    survey : str, optional
        Override the survey directory. By default it is read from the XML.
    year : str or int, optional
        The archive's year directory, if it is not the last year in the
        product id.
    session : requests.Session, optional
        Reusable HTTP session.
    timeout : float, optional
        Request timeout in seconds.

    Returns
    -------
    pathlib.Path
        Where the file was stored.
    """
    url = emtf_xml_url(product_id, year=year)
    try:
        response = http_get(url, timeout=timeout, session=session)
    except Exception as exc:
        if _missing_from_archive(exc):
            raise FileNotFoundError(
                f"No EMTF XML on the EarthScope archive at {url}. Check the "
                "product id (bezpy.data.search_mt() lists them, as does "
                f"{_EMTF_PORTAL_URL}), or pass year=... if it is filed under "
                "a different year."
            ) from exc
        raise
    return store_mt_xml(response.text, survey=survey)


def download_mt_spud(bundle_id, survey=None, session=None, timeout=60):
    """Retired: IRIS SPUD no longer exists. Use :func:`download_mt_earthscope`.

    Numeric SPUD page ids (``ds.iris.edu/spud/emtf/<id>``) cannot be resolved
    any more and raise :class:`SpudRetiredError` with migration advice. A
    string that is an EMTF product id is forwarded to
    :func:`download_mt_earthscope` with a ``DeprecationWarning``.
    """
    if isinstance(bundle_id, str) and not bundle_id.strip().isdigit():
        warnings.warn(
            "download_mt_spud is deprecated (IRIS SPUD was retired); use "
            "bezpy.data.download_mt_earthscope(product_id).",
            DeprecationWarning,
            stacklevel=2,
        )
        return download_mt_earthscope(bundle_id, survey=survey, session=session, timeout=timeout)
    raise SpudRetiredError(_SPUD_RETIRED_MESSAGE)


# ----------------------------------------------------------------------------
# Search (discovery against the EarthScope archive)
# ----------------------------------------------------------------------------
def _emtf_index_path():
    return get_cache_dir("mt") / "earthscope_emtf_index.json"


def _rating(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _coordinate(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _catalog_row(entry):
    """One index row from an EarthScope portal catalog entry, or None."""
    path = str(entry.get("Path") or "").strip("/")
    year, _, name = path.partition("/")
    if not name.startswith(_PRODUCT_DIR_PREFIX):
        return None  # not a transfer function directory
    survey = entry.get("Survey") or entry.get("Project") or "unknown"
    return {
        "product_id": name[len(_PRODUCT_DIR_PREFIX) :],
        "path": path,
        "code": entry.get("Site ID") or entry.get("SiteID"),
        "name": entry.get("Site Name") or entry.get("SiteName"),
        "survey": survey,
        "project": entry.get("Project"),
        "start": entry.get("Start Date") or entry.get("Start Time (UTC)"),
        "end": entry.get("End Date") or entry.get("End Time (UTC)"),
        "latitude": _coordinate(entry.get("Latitude")),
        "longitude": _coordinate(entry.get("Longitude")),
        "rating": _rating(entry.get("Quality")),
        "release_status": entry.get("Release Status"),
    }


def _read_index(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _index_is_complete(path):
    """True if the cached index exists and every catalog year was downloaded."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return bool(payload["rows"]) and not payload.get("failed_years")
    except (OSError, ValueError, KeyError, TypeError):
        return False


def fetch_emtf_index(refresh=False, session=None, timeout=60):
    """Download (and cache) the EarthScope catalog of every transfer function.

    The EarthScope EMTF portal publishes its site catalog as one small JSON
    file per year (``<portal>/catalog/emtf/<year>/surveys.json``, listed by
    ``catalog/emtf/index.json``) with each transfer function's location,
    survey, quality rating, and archive path. :func:`search_mt` filters it
    locally. It is cached on disk and reused until ``refresh=True``
    re-downloads it. A catalog with years that failed to download is still
    written (so a search can use what was fetched) but is treated as stale and
    downloaded again on the next call. Returns the cached path.
    """
    import requests

    path = _emtf_index_path()
    if not refresh and _index_is_complete(path):
        return path

    getter = session if session is not None else requests.Session()
    index = http_get(f"{_EMTF_CATALOG_URL}/index.json", timeout=timeout, session=getter).json()
    years = index.get("years", []) if isinstance(index, dict) else []
    rows, failed = [], []
    for year in years:
        try:
            entries = http_get(
                f"{_EMTF_CATALOG_URL}/{year}/surveys.json", timeout=timeout, session=getter
            ).json()
        except Exception:  # one missing year must not sink the whole catalog
            failed.append(str(year))
            continue
        rows.extend(row for row in map(_catalog_row, entries or []) if row is not None)
    if not rows:
        raise RuntimeError(f"The EarthScope EMTF catalog at {_EMTF_CATALOG_URL} listed no sites.")
    if failed:
        warnings.warn(
            f"Could not read the EarthScope EMTF catalog for {', '.join(failed)}; "
            "those years are left out of the index, and the download is retried "
            "on the next search.",
            stacklevel=2,
        )
    payload = {
        "source": _EMTF_CATALOG_URL,
        "last_updated": index.get("lastUpdated") if isinstance(index, dict) else None,
        "failed_years": failed,
        "rows": sorted(rows, key=lambda row: row["path"]),
    }
    _atomic_write_text(path, json.dumps(payload))
    return path


_SEARCH_COLUMNS = [
    "product_id",
    "code",
    "name",
    "survey",
    "project",
    "start",
    "end",
    "latitude",
    "longitude",
    "rating",
    "path",
]


def search_mt(
    *,
    bbox=None,
    survey=None,
    min_rating=None,
    country=None,
    refresh=False,
    session=None,
    timeout=60,
):
    """Search the EarthScope EMTF archive for transfer functions to download.

    Filters the cached EarthScope catalog (see :func:`fetch_emtf_index`,
    downloaded on first use); the returned ``product_id`` column feeds
    :func:`download_mt_earthscope` (or use :func:`download_mt_search` to fetch
    every match in one call).

    Parameters
    ----------
    bbox : tuple, optional
        ``(west, south, east, north)`` in degrees; keep sites inside it.
    survey : str, optional
        Case-insensitive substring match on the survey/project name or product
        id (e.g. ``"JMA"`` or ``"INTERMAGNET"`` for the Japanese observatories).
    min_rating : int, optional
        Drop sites rated below this (1-5); sites with no rating are kept.
    country : str, optional
        Case-insensitive substring match on the site name, which ends with the
        country (e.g. ``"Flathead Basin, BC, Canada"``).
    refresh : bool, optional
        Re-download the catalog instead of using the cached copy.

    Returns
    -------
    pandas.DataFrame
        One row per matching transfer function (``product_id``, ``code``,
        ``name``, ``survey``, ``project``, ``start``, ``end``, ``latitude``,
        ``longitude``, ``rating``, ``path``), sorted by survey then code.
    """
    rows = _read_index(fetch_emtf_index(refresh=refresh, session=session, timeout=timeout))
    matches = []
    for row in rows or []:
        if row["latitude"] is None or row["longitude"] is None or not row["code"]:
            continue
        if survey is not None:
            haystack = f"{row['survey']} {row['project']} {row['product_id']}".lower()
            if survey.lower() not in haystack:
                continue
        if country is not None and country.lower() not in str(row["name"]).lower():
            continue
        if min_rating is not None and row["rating"] is not None and row["rating"] < min_rating:
            continue
        if bbox is not None and not _in_bbox(row["longitude"], row["latitude"], bbox):
            continue
        matches.append({column: row.get(column) for column in _SEARCH_COLUMNS})
    df = pd.DataFrame(matches, columns=_SEARCH_COLUMNS)
    if not df.empty:
        df = df.sort_values(["survey", "code"]).reset_index(drop=True)
    return df


def download_mt_search(
    *,
    bbox=None,
    survey=None,
    min_rating=None,
    country=None,
    refresh=False,
    session=None,
    timeout=60,
    verbose=False,
):
    """Search the EarthScope archive and download every matching transfer function.

    Runs :func:`search_mt` with the given filters, then downloads each result
    (skipping sites already stored under the same survey). Returns the list of
    stored paths. See :func:`search_mt` for the filter arguments.
    """
    import requests

    getter_session = session if session is not None else requests.Session()
    catalog = search_mt(
        bbox=bbox,
        survey=survey,
        min_rating=min_rating,
        country=country,
        refresh=refresh,
        session=getter_session,
    )
    stored = []
    for row in catalog.itertuples():
        dest = _site_path(row.survey, row.code)
        if dest.exists():
            stored.append(dest)
            continue
        if verbose:
            print(f"downloading {row.code} ({row.survey}) [{row.product_id}]")
        stored.append(
            download_mt_earthscope(
                row.path, survey=row.survey, session=getter_session, timeout=timeout
            )
        )
    return stored


# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
def stored_mt_surveys():
    """Return the sorted list of survey directories present in the archive."""
    root = get_cache_dir("mt", create=False)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def _find_site_files(code=None, survey=None):
    """Yield stored XML paths, optionally filtered by code and/or survey."""
    root = get_cache_dir("mt", create=False)
    if not root.exists():
        return
    surveys = [survey] if survey is not None else stored_mt_surveys()
    for survey_name in surveys:
        survey_dir = _survey_dir(survey_name, create=False)
        if not survey_dir.exists():
            continue
        pattern = f"{_sanitize(code)}.xml" if code is not None else "*.xml"
        yield from sorted(survey_dir.glob(pattern))


def load_mt_site(code, survey=None):
    """Load one stored MT site as a :class:`bezpy.mt.Site3d`.

    Raises ``FileNotFoundError`` if the code is not stored. If the same code
    exists in multiple surveys, pass ``survey`` to disambiguate (otherwise the
    first match is returned with a warning).
    """
    from ..mt import read_xml

    matches = list(_find_site_files(code=code, survey=survey))
    if not matches:
        raise FileNotFoundError(
            f"No stored MT site {code!r}"
            + (f" in survey {survey!r}" if survey else "")
            + ". Download it first with bezpy.data.download_mt()."
        )
    if len(matches) > 1:
        warnings.warn(
            f"MT site {code!r} exists in multiple surveys "
            f"({', '.join(p.parent.name for p in matches)}); loading "
            f"{matches[0].parent.name}. Pass survey=... to choose.",
            stacklevel=2,
        )
    return read_xml(str(matches[0]))


def load_mt_sites(survey=None, bbox=None, min_rating=None):
    """Load stored MT sites as a list of :class:`bezpy.mt.Site3d`.

    Parameters
    ----------
    survey : str, optional
        Restrict to a single survey.
    bbox : tuple, optional
        ``(west, south, east, north)`` in degrees; only sites inside are
        returned.
    min_rating : int, optional
        Only return sites with data-quality rating >= this value.
    """
    from ..mt import read_xml

    sites = []
    for path in _find_site_files(survey=survey):
        site = read_xml(str(path))
        if min_rating is not None and (site.rating is None or site.rating < min_rating):
            continue
        if bbox is not None and not _in_bbox(site.longitude, site.latitude, bbox):
            continue
        sites.append(site)
    return sites


def mt_inventory(survey=None):
    """Summarize the stored MT archive as a :class:`pandas.DataFrame`.

    One row per stored site (code, survey, network, country, year, location,
    rating, path). Empty (with the expected columns) if nothing is stored.
    """
    columns = [
        "code",
        "survey",
        "network",
        "country",
        "year",
        "latitude",
        "longitude",
        "rating",
        "path",
    ]
    rows = []
    for path in _find_site_files(survey=survey):
        header = _parse_header(ET.parse(path).getroot())
        rows.append(
            {
                "code": header["code"],
                "survey": path.parent.name,
                "network": header["network"],
                "country": header["country"],
                "year": header["year"],
                "latitude": header["latitude"],
                "longitude": header["longitude"],
                "rating": header["rating"],
                "path": str(path),
            }
        )
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        df = df.sort_values(["survey", "code"]).reset_index(drop=True)
    return df
