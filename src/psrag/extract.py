"""LLM extraction of structured fields from each report, for trend analysis.

What goes in: the executive summary / key findings / causes / conclusions
sections of each report (selected by page heuristics, capped at ~24k words),
not the whole PDF. That keeps cost ~5-10x lower than sending 150-page reports
and those sections are where the CSB states causes explicitly.

What comes out (validated by a Pydantic schema via structured outputs):
incident type, equipment (normalised categories + free text), chemicals,
root/contributing causes mapped onto a fixed taxonomy, consequences.

A fixed taxonomy (rather than free text) is what makes the trend charts
meaningful - "inadequate MOC" and "management of change not performed" must
land in the same bucket.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .llm import LLM
from .parse import Page

log = logging.getLogger(__name__)

IncidentType = Literal[
    "fire_explosion", "vapor_cloud_explosion", "dust_explosion", "toxic_release", "runaway_reaction",
    "boiler_or_vessel_rupture", "asphyxiation_confined_space", "hot_work_explosion", "other",
]
EquipmentCategory = Literal[
    "storage_tank", "pressure_vessel_reactor", "heat_exchanger", "distillation_column", "furnace_heater_boiler",
    "piping_valve_flange", "pump_compressor", "relief_flare_vent_system", "dust_collector_conveyor",
    "hose_transfer_loading", "instrumentation_control_system", "electrical_ignition_source", "building_ventilation", "other",
]
CauseCategory = Literal[
    "mechanical_integrity_inspection", "corrosion_material_failure", "management_of_change",
    "process_hazard_analysis", "operating_procedures", "training_competency", "safeguards_interlocks_alarms",
    "pressure_relief_design", "reactive_chemical_hazards", "combustible_dust_hazards", "hot_work_permit",
    "emergency_planning_response", "safety_culture_management_oversight", "regulatory_gaps",
    "design_engineering", "human_factors", "contractor_management", "facility_siting", "other",
]


class Cause(BaseModel):
    category: CauseCategory
    description: str = Field(description="One short sentence (max ~30 words) in the report's own terms")
    is_root_cause: bool = Field(description="True if the report presents it as a root/primary cause, False if contributing")


class ReportFields(BaseModel):
    """Structured summary of one CSB investigation report."""

    facility_name: str
    facility_type: str = Field(description="e.g. petroleum refinery, chemical plant, fertilizer storage, food processing")
    incident_date: str = Field(description="YYYY-MM-DD if stated, else empty string")
    incident_types: list[IncidentType] = Field(min_length=1, max_length=3)
    chemicals: list[str] = Field(max_length=8, description="Chemicals or materials involved in the release/fire/explosion")
    equipment_categories: list[EquipmentCategory] = Field(min_length=1, max_length=4)
    equipment_involved: list[str] = Field(max_length=8, description="Specific equipment named in the report")
    causes: list[Cause] = Field(min_length=1, max_length=8, description="Root and contributing causes the report states (most important first)")
    fatalities: int | None = Field(description="Number of deaths, null if not stated")
    injuries: int | None = Field(description="Number of injuries, null if not stated")
    one_sentence_summary: str


SYSTEM = """You extract structured data from U.S. Chemical Safety Board investigation reports for a \
research database. Use only what the excerpt states. Map each cause onto the closest allowed \
category; use "other" rather than forcing a poor fit. Include every cause or finding the report \
presents as causal or contributing (typically 3-10). Use null/empty values when not stated."""

_CAUSE_RE = re.compile(r"\b(probable cause|root causes?|causal factors?|cause of the incident|contribut\w+ to the (incident|severity))\b", re.I)
_ISSUE_RE = re.compile(r"\b(safety issues?|key (lessons|findings)|findings|conclusions?|executive summary)\b", re.I)
_ACRONYM_RE = re.compile(r"\b(acronyms|abbreviations)\b", re.I)


def _page_score(p: Page) -> float:
    """How likely a page states causes/findings (higher is better)."""
    if _ACRONYM_RE.search(p.text[:300]):
        return -1.0
    return 3.0 * len(_CAUSE_RE.findall(p.text)) + 2.0 * bool(_ISSUE_RE.search(p.text[:500])) + 0.5 * bool(_ISSUE_RE.search(p.text))


def select_key_text(pages: list[Page], max_words: int = 24000) -> str:
    """Pick the pages most likely to state causes and findings, up to ``max_words``, in page order.

    Pages are ranked by cause/finding keywords (probable cause, root cause, contributing,
    safety issues, conclusions, executive summary); acronym lists are skipped.
    """
    ranked = sorted((p for p in pages if _page_score(p) > 0), key=lambda p: (-_page_score(p), p.page))
    chosen, n = [], 0
    for p in ranked:
        w = len(p.text.split())
        if n + w > max_words:
            continue
        chosen.append(p)
        n += w
    return "\n\n".join(f"--- page {p.page} ---\n{p.text}" for p in sorted(chosen, key=lambda p: p.page))


def extract_report(
    llm: LLM, title: str, pages: list[Page], effort: str | None = "low", max_words: int = 24000
) -> tuple[ReportFields, dict]:
    """Run structured extraction for one report; returns (fields, usage)."""
    excerpt = select_key_text(pages, max_words=max_words)
    user = f"<report_title>{title}</report_title>\n<excerpt>\n{excerpt}\n</excerpt>\n\nExtract the fields."
    fields, resp = llm.complete_json(SYSTEM, user, ReportFields, max_tokens=6000, effort=effort)
    return fields, {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens, "model": resp.model}


def load_extractions(path: Path) -> dict[str, dict]:
    """``report_id -> fields dict`` from the JSONL produced by ``scripts/extract_fields.py``."""
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out[rec["report_id"]] = rec
    return out
