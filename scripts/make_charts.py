"""Produce trend charts in results/figures/ from data/extractions.jsonl and data/metadata.csv."""

from __future__ import annotations

import pandas as pd

from psrag.analysis import (
    plot_cause_by_equipment,
    plot_reports_by_decade_and_sector,
    plot_retrieval_comparison,
    plot_top_causes,
)
from psrag.config import load_config
from psrag.extract import load_extractions


def main() -> None:
    cfg = load_config()
    figs = cfg.path("results_dir") / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(cfg.path("metadata_csv"), keep_default_na=False)
    print(plot_reports_by_decade_and_sector(meta, figs / "corpus_by_sector.png"))
    rm = cfg.path("results_dir") / "retrieval_metrics.csv"
    if rm.exists():
        print(plot_retrieval_comparison(pd.read_csv(rm), figs / "retrieval_comparison.png"))
    ex = load_extractions(cfg.path("extractions_jsonl"))
    if not ex:
        print("no extractions yet - run scripts/extract_fields.py first")
        return
    print(plot_top_causes(ex, figs / "top_causes.png"))
    print(plot_cause_by_equipment(ex, figs / "causes_by_equipment.png"))


if __name__ == "__main__":
    main()
