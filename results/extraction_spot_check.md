# Spot-check of LLM-extracted fields (17 reports)

Extractor: Qwen2.5-3B-Instruct (Q4_K_M, local), JSON-schema constrained decoding, ~2,200-word
excerpt per report chosen for cause/finding content (`psrag.extract.select_key_text`).
Checked against the executive summaries / cause sections of 17 reports the reviewer had read in
full while writing the test set. Reviewer: the AI assistant that built the project.

| Field | Correct | Accuracy | Notes |
|---|---:|---:|---|
| Equipment category (main failed equipment among those listed) | 14 / 17 | **82%** | misses: Givaudan (listed relief system, not reactor), LyondellBasell (pressure vessel, not valve), Evergreen (pumps/heat exchanger instead of the FRP tower) |
| Incident type | 14 / 17 | **82%** | misses: PEMEX and LyondellBasell labelled `hot_work_explosion` (both toxic releases), Loy-Lange `other` (vessel rupture) |
| First-listed root cause category | 11 / 17 | **65%** | misses: Shell (`reactive_chemical_hazards`; CSB: inadvertent valve opening + admin controls), Clairton (`process_hazard_analysis` for a missing procedure), Givaudan (`facility_siting`), PEMEX (all `other`), Marathon (`process_hazard_analysis` for a procedure gap), Watson (`design_engineering` for a degraded hose) |
| Fatalities (exact) | 6 / 17 | **35%** | e.g. Kuraray "23" (23 were injured, 0 died), Cuisine Solutions "4" (0 died), Loy-Lange "0" (4 died) |

**Decisions taken from this check**

* Trend charts use **cause and equipment categories only**, labelled exploratory, with the accuracy
  above in the caption. Fatality and injury counts are **not charted**; the CSB metadata or the
  reports themselves should be used for consequences.
* Descriptions (free text) are usually faithful paraphrases of the report's own cause statements
  even when the category is wrong, so the `description` field is the better input for any manual
  coding.
* Likely improvements (not run here): a larger model, a two-step prompt (extract cause sentences,
  then classify each), or few-shot examples per category.
