# Manual review of NLI faithfulness (12 random answers, 28 sentences)

Sample: the 12 answers drawn with `random.Random(7)` in `scripts/run_eval.py report`
(q21, q10, q26, q42, q04, q05, q35, q07, q24, q38, q47, q33). For every sentence, the reviewer
read the passage(s) it cites (or inherits, lenient mode) and judged whether the passage supports
it, then compared with the NLI verdict (`cross-encoder/nli-deberta-v3-base`, 3-sentence windows).
Reviewer: the AI assistant that built the project. The rows below can be re-checked against
`results/generation_runs.jsonl` and `results/faithfulness.jsonl`.

| | Reviewer: supported | Reviewer: not supported |
|---|---:|---:|
| **NLI: supported** | 11 | 0 |
| **NLI: not supported** | 5 | 12 |

* **Agreement: 23 / 28 = 82%.**
* **NLI precision = 100%** (no unsupported sentence was passed). **NLI recall = 69%** (11 of 16
  supported sentences detected).
* Reviewer faithfulness on the sample: 16 / 28 = **57%**, vs. NLI 11 / 28 = 39%. Excluding q42,
  an answer with no citation markers at all (8 sentences, unsupported by definition), the reviewer
  figure is 16 / 20 = **80%**.

**Conclusion:** the NLI score is a conservative lower bound on faithfulness. The automatic metric
misses near-verbatim paraphrases (q35 "initiated in the enclosed steel belt conveyor", q38 "HTHA",
p = 0.42) and loosely worded summaries (q33).

## NLI false negatives (reviewer judged supported)

| Q | Sentence (abridged) | Source text |
|---|---|---|
| q35 | first dust explosion started in the enclosed steel belt conveyor below the silos | "the first dust explosion initiated in the enclosed steel belt conveyor located below the sugar silos" |
| q38 | damage mechanism was High Temperature Hydrogen Attack (HTHA) | "catastrophically ruptured because of High Temperature Hydrogen Attack (HTHA)" |
| q47 | a failure in the chlorine cooler allowed chlorine to enter the coolant system | "the immediate cause ... was a failure in the chlorine cooler, which allowed chlorine to enter the coolant system" *(faithful to the passage, but the answer is wrong: it answers a false-premise question from an unrelated report)* |
| q33 | workers relied on flange-locking devices used during the Sulfur Unit turnaround | "the Repcon boilermakers relied on the flange-locking devices they had previously used during the Sulfur Unit turnaround" |
| q33 | misplaced/inconsistent tags led workers to open an active line believing it was Blind 407 | "An unlocked flange-locking device on ARU7 piping led the Repcon boilermakers to mistakenly choose an active line ... believing it to be the Blind 407 location" |

## Unsupported sentences both agree on

* **q42** (8 sentences): the answer has no `[S#]` markers. It also mislabels the Honeywell HF release as "Husky Superior Refinery".
* **q04** (2 sentences): true statements, but they inherit citation S5, which does not contain them (miscited).
* **q24** (2 sentences): "the valve failed *because* it had a hairline crack" is a causal leap; the passage only reports the crack.

## Failure modes of the 3B local model seen across all 51 answers

1. **Citation formatting:** 7 of 47 answerable answers (15%) carry no `[S#]` markers (q19, q20, q39, q42-q45). Some paste retrieved passages verbatim.
2. **False premises:** for a fictional incident (q47) the model answered from an unrelated report instead of abstaining (1 of 4 unanswerable questions).
3. **Conflation across sources** in cross-report questions (q42, q46).
