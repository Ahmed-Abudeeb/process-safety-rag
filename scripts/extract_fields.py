"""Run LLM structured extraction over every report and merge fields into metadata.csv.

Resumable: reports already in ``data/extractions.jsonl`` are skipped.

Usage::

    python scripts/extract_fields.py [--limit 5]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict

from tqdm import tqdm

from psrag.config import load_config
from psrag.extract import extract_report, load_extractions
from psrag.llm import effort_for, get_llm
from psrag.parse import Page
from psrag.scrape import read_metadata, write_metadata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    out_path = cfg.path("extractions_jsonl")
    done = load_extractions(out_path)

    pages: dict[str, list[Page]] = defaultdict(list)
    with open(cfg.path("processed_dir") / "pages.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            pages[d["report_id"]].append(Page(**d))

    reports = read_metadata(cfg.path("metadata_csv"))
    llm = get_llm(cfg, "extraction")
    todo = [r for r in reports if r.report_id not in done][: args.limit]
    tot_in = tot_out = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for r in tqdm(todo, desc="extract"):
            try:
                fields, usage = extract_report(
                    llm, r.title, pages[r.report_id], effort_for(cfg, "extraction"), cfg["extraction"]["max_words"]
                )
            except Exception as exc:
                logging.warning("extraction failed for %s: %s", r.report_id, str(exc)[:300].replace("\n", " "))
                continue
            rec = {"report_id": r.report_id, **fields.model_dump(), "_usage": usage}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[r.report_id] = rec
            tot_in += usage["input_tokens"]
            tot_out += usage["output_tokens"]
    logging.info("this run: %d input tokens, %d output tokens", tot_in, tot_out)

    # merge into the metadata table
    for r in reports:
        rec = done.get(r.report_id)
        if rec:
            r.chemicals = "; ".join(dict.fromkeys(rec["chemicals"]))
            r.equipment = "; ".join(dict.fromkeys(rec["equipment_categories"]))
            r.incident_type = "; ".join(dict.fromkeys(rec["incident_types"]))
    write_metadata(reports, cfg.path("metadata_csv"))


if __name__ == "__main__":
    main()
