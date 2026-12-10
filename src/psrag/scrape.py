"""Polite downloader for public U.S. Chemical Safety Board (CSB) investigation reports.

CSB reports are U.S. federal government works (public domain). The crawler:

* respects ``robots.txt`` (checked with :mod:`urllib.robotparser`),
* waits ``corpus.request_delay_s`` seconds between *every* HTTP request,
* identifies itself with a descriptive User-Agent,
* caches everything on disk, so re-runs only fetch what is missing.

Only the "Final Report" PDF of each completed investigation is downloaded; PDFs
are git-ignored and only the small metadata table is committed.
"""

from __future__ import annotations

import csv
import html
import logging
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import requests

log = logging.getLogger(__name__)

_ITEM_RE = re.compile(
    r'<a href="(?P<href>/[^"]+/)" id="CT_Main_0_rptInvestigations_ctl\d+_href"[^>]*>'
    r"<b>(?P<title>.*?)</b></a>(?P<body>.*?)class=\"rmore\"",
    re.S,
)
_LOCATION_RE = re.compile(r"<b>Location:</b>\s*([^<]+)")
_RELEASED_RE = re.compile(r"Final Report Released On:</b>\s*([0-9/]+)")
_DETAIL_FIELD_RE = r"{label}:\s*</strong>\s*(?:<[^>]+>\s*)*([^<]+)"
_TOKEN_RE = re.compile(
    r'lnkCategory">\s*(?P<cat>[^<]+?)\s*</a>'
    r'|href="(?P<pdf>/assets/[^"]+?\.pdf)(?:\?[^"]*)?"[^>]*lnkDocument"[^>]*>(?P<doc>[^<]*)',
    re.I,
)
_FINAL_CATEGORIES = ("final report", "final investigation report", "case study", "investigation report")


@dataclass
class Investigation:
    """One CSB investigation and the metadata we can get without the LLM.

    ``chemicals`` / ``equipment`` / ``incident_type`` are filled later by the
    LLM extraction step (:mod:`psrag.extract`) and merged into ``metadata.csv``.
    """

    report_id: str
    title: str
    url: str
    location: str = ""
    state: str = ""
    incident_date: str = ""
    report_date: str = ""
    accident_type: str = ""          # CSB's own taxonomy, e.g. "Oil and Refining - Fire and Explosion"
    facility_type: str = ""          # left side of accident_type
    pdf_url: str = ""
    pdf_title: str = ""
    pdf_path: str = ""
    n_pages: int = 0
    chemicals: str = ""
    equipment: str = ""
    incident_type: str = ""
    summary: str = field(default="", repr=False)


def slug_from_url(url: str) -> str:
    """``https://www.csb.gov/bp-america-texas-city-refinery-explosion/`` -> ``bp-america-texas-city-refinery-explosion``."""
    path = urlparse(url).path.strip("/").replace("/", "-")
    return re.sub(r"-+", "-", path).strip("-")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def _us_date_to_iso(d: str) -> str:
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", d.strip())
    return f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}" if m else ""


def parse_listing(page_html: str, base_url: str) -> list[Investigation]:
    """Parse one page of the "completed investigations" listing."""
    out: list[Investigation] = []
    for m in _ITEM_RE.finditer(page_html):
        body = m.group("body")
        url = urljoin(base_url, m.group("href"))
        loc = _LOCATION_RE.search(body)
        rel = _RELEASED_RE.search(body)
        location = _clean(loc.group(1)) if loc else ""
        location = re.sub(r"\s+,", ",", location)
        state_match = re.search(r",\s*([A-Z]{2})\b", location)
        out.append(
            Investigation(
                report_id=slug_from_url(url),
                title=_clean(m.group("title")),
                url=url,
                location=location,
                state=state_match.group(1) if state_match else "",
                report_date=_us_date_to_iso(rel.group(1)) if rel else "",
            )
        )
    return out


def parse_detail(page_html: str, inv: Investigation, base_url: str) -> Investigation:
    """Fill accident date/type and the final-report PDF link from an investigation page."""
    flat = page_html
    for label, attr in (("Accident Occurred On", "incident_date"), ("Accident Type", "accident_type")):
        m = re.search(_DETAIL_FIELD_RE.format(label=re.escape(label)), flat)
        if m:
            val = _clean(m.group(1))
            setattr(inv, attr, _us_date_to_iso(val) if attr == "incident_date" else val)
    if not inv.accident_type:  # fallback for slightly different markup
        m = re.search(r"Accident Type:\s*(?:<[^>]+>\s*)*([^<|]+)", flat)
        inv.accident_type = _clean(m.group(1)) if m else ""
    if not inv.incident_date:
        m = re.search(r"Accident Occurred On:\s*(?:<[^>]+>\s*)*([0-9/]+)", flat)
        inv.incident_date = _us_date_to_iso(m.group(1)) if m else ""
    inv.facility_type = inv.accident_type.split(" - ")[0].strip() if inv.accident_type else ""
    desc = re.search(r"Investigation Status:.*?</div>(.*?)</div>", flat, re.S)
    inv.summary = _clean(desc.group(1))[:1500] if desc else ""

    inv.candidates = [(urljoin(base_url, p), t) for p, t in final_report_candidates(flat)]  # type: ignore[attr-defined]
    if inv.candidates:  # type: ignore[attr-defined]
        inv.pdf_url, inv.pdf_title = inv.candidates[0]  # type: ignore[attr-defined]
    return inv


def final_report_candidates(page_html: str) -> list[tuple[str, str]]:
    """Ranked ``(pdf_path, link_text)`` candidates for the main final report on an investigation page.

    Documents are grouped under category headers in page order. Ranking:
    1. CSB-authored report titles ("final", "investigation report", "case study") in a final-report category,
    2. any other document in a final-report category,
    3. report-like titles anywhere on the page.
    Spanish versions, transcripts, testimony and the generic "Business Case for Safety" sheet are excluded.
    """
    current_cat = ""
    docs: list[tuple[str, str, str]] = []
    for m in _TOKEN_RE.finditer(page_html):
        if m.group("cat"):
            current_cat = _clean(m.group("cat")).lower()
        elif m.group("pdf"):
            docs.append((current_cat, m.group("pdf"), _clean(m.group("doc"))))

    bad = ("spanish", "español", "espanol", "spa.pdf", "_sp.pdf", "transcript", "testimony", "business case", "status change", "schedule", "closure plan", "update:")
    reportish = re.compile(r"final|investigation report|case study|report", re.I)
    ranked: list[tuple[int, str, str]] = []
    for cat, path, title in docs:
        if any(b in (title + path).lower() for b in bad):
            continue
        in_final = any(cat.startswith(c) for c in _FINAL_CATEGORIES)
        if in_final and reportish.search(title) and not re.search(r"panel", title, re.I):
            rank = 0
        elif in_final:
            rank = 1
        elif re.search(r"final (investigation )?report|investigation report|case study", title, re.I):
            rank = 2
        else:
            continue
        ranked.append((rank, path, title))
    seen, out = set(), []
    for _r, path, title in sorted(ranked, key=lambda x: x[0]):
        if path not in seen:
            seen.add(path)
            out.append((path, title))
    return out


def choose_final_report(page_html: str) -> tuple[str, str]:
    """Best candidate from :func:`final_report_candidates` (``("", "")`` if none)."""
    c = final_report_candidates(page_html)
    return c[0] if c else ("", "")


class PoliteSession:
    """``requests.Session`` wrapper that enforces robots.txt and a fixed delay."""

    def __init__(self, base_url: str, user_agent: str, delay_s: float = 2.0) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self.delay_s = delay_s
        self._last = 0.0
        self.robots = robotparser.RobotFileParser()
        try:
            resp = self.session.get(urljoin(base_url, "/robots.txt"), timeout=30)
            self.robots.parse(resp.text.splitlines())
        except requests.RequestException:  # pragma: no cover - network dependent
            log.warning("could not read robots.txt; proceeding conservatively")
            self.robots.parse([])
        self.user_agent = user_agent

    def get(self, url: str, retries: int = 3, **kw) -> requests.Response:
        """GET with robots.txt check, fixed politeness delay and exponential backoff on 5xx/timeouts."""
        if not self.robots.can_fetch(self.user_agent, url):
            raise PermissionError(f"robots.txt disallows {url}")
        timeout = kw.pop("timeout", 120)
        for attempt in range(retries + 1):
            wait = self.delay_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self.session.get(url, timeout=timeout, **kw)
                # csb.gov answers some errors with a redirect to /500.aspx and a 200
                if resp.status_code >= 500 or "/500.aspx" in resp.url:
                    raise requests.HTTPError(f"server error for {url}")
                resp.raise_for_status()
                return resp
            except (requests.HTTPError, requests.ConnectionError, requests.Timeout):
                if attempt == retries:
                    raise
                time.sleep(self.delay_s * 4 * 2**attempt)
            finally:
                self._last = time.monotonic()
        raise RuntimeError("unreachable")


def crawl_listing(sess: PoliteSession, listing_url: str, base_url: str, max_pages: int = 50) -> list[Investigation]:
    """Walk ``?pg=1..N`` until a page returns no items."""
    seen: dict[str, Investigation] = {}
    for pg in range(1, max_pages + 1):
        items = parse_listing(sess.get(f"{listing_url}?pg={pg}").text, base_url)
        if not items:
            break
        for it in items:
            seen.setdefault(it.report_id, it)
        log.info("listing page %d: %d items (total %d)", pg, len(items), len(seen))
    return list(seen.values())


def download_pdf(sess: PoliteSession, inv: Investigation, raw_dir: Path, max_mb: float) -> Path | None:
    """Download the final report PDF (skips if already on disk)."""
    if not inv.pdf_url:
        return None
    dest = raw_dir / f"{inv.report_id}.pdf"
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    resp = sess.get(inv.pdf_url, stream=True)
    size = int(resp.headers.get("Content-Length") or 0)
    if size and size > max_mb * 1e6:
        log.warning("skip %s: %.1f MB > limit", inv.report_id, size / 1e6)
        return None
    tmp = dest.with_suffix(".part")
    with open(tmp, "wb") as fh:
        for block in resp.iter_content(1 << 16):
            fh.write(block)
    head = tmp.read_bytes()[:5]
    if head != b"%PDF-":
        tmp.unlink(missing_ok=True)
        log.warning("skip %s: not a PDF", inv.report_id)
        return None
    tmp.rename(dest)
    return dest


def validate_pdf(path: Path, min_pages: int = 8, seen_hashes: set[str] | None = None) -> str:
    """Return "" if the file looks like a real investigation report, else a reason.

    Guards seen in practice: transient server errors that serve a generic
    one-page document instead of the report, and duplicate downloads.
    """
    import hashlib

    import pymupdf

    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if seen_hashes is not None and digest in seen_hashes:
        return "duplicate of another downloaded PDF"
    try:
        with pymupdf.open(path) as doc:
            if doc.page_count < min_pages:
                return f"only {doc.page_count} pages"
    except Exception as exc:  # corrupt file
        return f"unreadable: {exc}"
    if seen_hashes is not None:  # only accepted files are remembered
        seen_hashes.add(digest)
    return ""


METADATA_FIELDS = [f.name for f in fields(Investigation)]


def write_metadata(rows: list[Investigation], path: Path) -> None:
    """Write the metadata table (one row per report) as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=METADATA_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def read_metadata(path: Path) -> list[Investigation]:
    """Read ``metadata.csv`` back into :class:`Investigation` objects."""
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        r["n_pages"] = int(r.get("n_pages") or 0)
        out.append(Investigation(**{k: r.get(k, "") for k in METADATA_FIELDS}))
    return out
