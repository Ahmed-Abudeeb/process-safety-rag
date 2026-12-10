"""Parse PDFs, chunk them with one or both strategies, embed and persist the indexes.

Parsed pages and embeddings are cached per report (keyed by a content hash),
so adding reports or re-running only processes what changed.

Usage::

    python scripts/build_index.py                       # both strategies (for the comparison)
    python scripts/build_index.py --strategies structure
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time

import numpy as np
from tqdm import tqdm

from psrag.chunking import chunk_pages
from psrag.config import ROOT, load_config
from psrag.parse import Page, parse_pdf
from psrag.retrieval import Embedder, save_index
from psrag.scrape import read_metadata


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategies", nargs="+", default=["fixed", "structure"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    out_dir = cfg.path("processed_dir")
    cache = out_dir / "cache"
    (cache / "pages").mkdir(parents=True, exist_ok=True)

    reports = read_metadata(cfg.path("metadata_csv"))
    all_pages: dict[str, list[Page]] = {}
    for r in tqdm(reports, desc="parse"):
        pdf = ROOT / r.pdf_path
        key = cache / "pages" / f"{r.report_id}-{pdf.stat().st_size}.jsonl"
        if key.exists():
            pages = [Page(**json.loads(l)) for l in key.read_text(encoding="utf-8").splitlines()]
        else:
            pages = parse_pdf(pdf, r.report_id)
            key.write_text("\n".join(json.dumps(p.__dict__) for p in pages), encoding="utf-8")
        all_pages[r.report_id] = pages
    with open(out_dir / "pages.jsonl", "w", encoding="utf-8") as fh:
        for pages in all_pages.values():
            for p in pages:
                fh.write(json.dumps(p.__dict__) + "\n")
    logging.info("parsed %d reports, %d pages", len(all_pages), sum(map(len, all_pages.values())))

    e = cfg["embeddings"]
    embedder = Embedder(e["model"], e["query_prefix"], e["batch_size"])
    model_tag = _sha(e["model"])
    stats = {}
    for strat in args.strategies:
        params = cfg["chunking"][strat]
        sdir = cache / f"emb-{strat}-{model_tag}-{_sha(json.dumps(params, sort_keys=True))}"
        sdir.mkdir(exist_ok=True)
        chunks, embs = [], []
        t0 = time.time()
        for rid, pages in tqdm(all_pages.items(), desc=f"embed {strat}"):
            ch = chunk_pages(pages, strat, params)
            f = sdir / f"{rid}-{_sha(''.join(c.text for c in ch))}.npy"
            if f.exists():
                emb = np.load(f)
            else:
                emb = embedder.embed_passages([c.text for c in ch])
                np.save(f, emb)
            chunks.extend(ch)
            embs.append(emb)
        emb = np.vstack(embs)
        save_index(chunks, emb, out_dir, strat, e["model"])
        n_words = [len(c.text.split()) for c in chunks]
        stats[strat] = {
            "n_reports": len(all_pages),
            "n_chunks": len(chunks),
            "mean_words": round(sum(n_words) / len(n_words), 1),
            "build_seconds": round(time.time() - t0, 1),
        }
        logging.info("%s: %s", strat, stats[strat])
    (out_dir / "index_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
