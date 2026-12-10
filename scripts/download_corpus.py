"""Download CSB final investigation reports and build ``data/metadata.csv``.

Usage::

    python scripts/download_corpus.py               # everything (≈130 reports, slow & polite)
    python scripts/download_corpus.py --max 20      # quick start
"""

from __future__ import annotations

import argparse
import logging

import pymupdf as fitz  # PyMuPDF
from tqdm import tqdm

from psrag.config import ROOT, load_config
from psrag.scrape import PoliteSession, crawl_listing, download_pdf, parse_detail, validate_pdf, write_metadata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max", type=int, default=None, help="max number of reports to download")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config()
    c = cfg["corpus"]
    raw_dir = cfg.path("raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    sess = PoliteSession(c["base_url"], c["user_agent"], c["request_delay_s"])

    invs = crawl_listing(sess, c["listing_url"], c["base_url"])
    limit = args.max or c.get("max_reports")
    kept = []
    kept_hashes: set[str] = set()
    for inv in tqdm(invs, desc="investigations"):
        if limit and len(kept) >= limit:
            break
        try:
            parse_detail(sess.get(inv.url).text, inv, c["base_url"])
        except Exception as exc:  # keep crawling on individual failures
            logging.warning("failed %s: %s", inv.report_id, exc)
            continue
        path = None
        # Try ranked candidate PDFs until one passes validation (page count, not a duplicate).
        for url, title in getattr(inv, "candidates", [])[:4]:
            inv.pdf_url, inv.pdf_title = url, title
            try:
                path = download_pdf(sess, inv, raw_dir, c["max_pdf_mb"])
            except Exception as exc:
                logging.warning("download failed %s (%s): %s", inv.report_id, url, exc)
                path = None
                continue
            if path is None:
                continue
            problem = validate_pdf(path, seen_hashes=kept_hashes)
            if not problem:
                break
            logging.warning("rejecting %s for %s: %s", url.rsplit("/", 1)[-1], inv.report_id, problem)
            path.unlink(missing_ok=True)
            path = None
        if path is None:
            logging.info("no usable final report PDF for %s", inv.report_id)
            continue
        with fitz.open(path) as doc:
            inv.n_pages = doc.page_count
        inv.pdf_path = str(path.relative_to(ROOT))
        kept.append(inv)

    write_metadata(kept, cfg.path("metadata_csv"))
    logging.info("wrote %d reports to %s", len(kept), cfg.path("metadata_csv"))


if __name__ == "__main__":
    main()
