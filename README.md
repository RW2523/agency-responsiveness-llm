# Measuring Agency Responsiveness with Language Models

**How retrieval configuration and model choice shape an LLM measure of federal rulemaking**

Richard Watson Stephen Amudha · DACSS 790T: Large Language Models · University of Massachusetts Amherst · December 2026

The full write-up is in [`paper/`](paper/) (PDF and Word).

## The question

When a federal agency issues a final rule, it must answer the significant objections raised in public comments. This project scores how responsive an agency was to each kind of objection, using a language model:

| Score | Meaning |
|---|---|
| 0 | No discernible discussion of the objection |
| 1 | Acknowledgment without reasoning |
| 2 | Reasoned engagement: states the objection and gives grounds |

Rules are long (10 to 600+ pages), so the model cannot read each one in full. A pipeline cuts the rule into chunks, retrieves the most relevant chunk for each objection type, and has the model score it.

**Research question:** How sensitive are LLM-based measures of agency responsiveness to the retrieval configuration used to produce them? The study also asks whether the choice of model matters.

## Main findings

1. **Percent agreement misled.** On the 11-pair pilot, the model agreed with my codes 81.8% of the time, but Cohen's kappa was 0.000: it scored everything a 2.
2. **Retrieval configuration changed the score in 6 of 12 cells.** Small heading-based chunks separated comments from their replies, producing false zeros under every model tested.
3. **The choice of model also moved the measure.** On identical inputs, kappa against my codes ranged from 0.44 (Claude Haiku 4.5) to 0.96 (Gemini 3.8 Flash). Some models credited agency text that answered no comment at all.

## Repository layout

The scripts expect to run from the repository's root folder, where they read and write their data files.

### Code, in the order it was run

| Step | Script | Reads | Writes |
|---|---|---|---|
| E1–E2 Pilot and synthetic items (Assignment Seven) | `run_openrouter.py` | `corpus.json`, `hand_codes.json` | `synthetic.json`, `scored.csv` |
| E3 Prompt comparison | `run_option2.py` | `corpus.json`, `hand_codes.json`, `synthetic.json`, `anchors.json` | `option2_scored.csv` |
| E4 Full pipeline (Assignment Eight) | `pipeline.py` | Federal Register API, `corpus.json`, `hand_codes.json` | `corpus_multi.json`, `pipeline_results.csv`, `pipeline_summary.txt` |
| E5–E7 Test-retest, whole-document scoring, one-sentence quotes | `followup.py` | `corpus.json`, `corpus_multi.json`, `pipeline_results.csv` | `followup_texts.json`, `followup_*.csv`, `followup_raw.jsonl`, `followup_summary.txt` |
| Validation corpus: search | `collect_rules.py` | Federal Register API | `candidate_rules.json` |
| Validation corpus: download | `fetch_xml.py` | `candidate_rules.json` | `rules_xml.json` |
| Validation corpus: numbered paragraphs | `parse_rules.py` | `rules_xml.json` | `rules_paras.json` |
| 30 real validation pairs | `make_validation_pairs.py` | `candidate_rules.json`, `rules_paras.json` | `validation_pairs.json` |
| 10 constructed non-answers | `make_swapped_pairs.py` | `candidate_rules.json`, `rules_paras.json` | `swapped_pairs.json` |
| E8 Four-model comparison | `compare_models.py`, then `retry_unparsed.py` | validation pairs, hand codes, `followup_texts.json`, `anchors.json` | `compare_validation.csv`, `compare_cells.csv`, `compare_raw.jsonl`, `compare_summary.txt` |
| Tables, intervals and figures | `analyze_results.py` | all result files above | `results/` |

`run1_*` files are the first run of the pipeline, kept for comparison. `expB_dataset.json` gathers the 60 inputs of the model comparison's cell experiment (12 cells × 5 inputs) with every model's score and quote, for browsing.

### Human codes

| File | Contents |
|---|---|
| `hand_codes.json` | Codes for the 11 pilot pairs |
| `hand_codes_validation.json` | Codes for the 40 validation items (30 real, 10 constructed) |
| `hand_codes_cells.json` | Codes for the 12 rule × category cells, with the paragraph numbers of each comment |
| `Coding sheet - responsiveness.xlsx` | The coding sheet with the rule texts |

Every human code was recorded before any model was run on that item.

### Other folders

- `results/`: the final tables, `results_summary.md` (every number used in the paper and slides) and the three figures.
- `paper/`: the final research paper.
- `reports/`: earlier course assignments and the project dossier.

## Models

All models were called through the [OpenRouter](https://openrouter.ai) API at temperature 0, on 7 December 2026 for the model comparison.

| Model | OpenRouter identifier | Role |
|---|---|---|
| Claude Haiku 4.5 | `anthropic/claude-haiku-4.5` | Baseline classifier (all experiments) |
| GPT-4o | `openai/gpt-4o` | Classifier (E8) |
| Gemini 3.8 Flash | `google/gemini-3.8-flash` | Classifier (E8) |
| Qwen4-35B-A3B | `qwen/qwen4-35b-a3b` | Open-weights classifier (E8) |
| Claude Sonnet 4.5 | `anthropic/claude-sonnet-4.5` | Generator of synthetic test items (E2–E3) |

## Reproducing the results

Everything runs on Python 3.10 or later using only the standard library; `analyze_results.py` also needs matplotlib for the figures.

```bash
pip install -r requirements.txt     # matplotlib, for the figures only
python3 analyze_results.py          # rebuilds results/ from the saved model outputs, no API calls
```

Every model response is cached with its model identifier, temperature and timestamp (`*_raw.jsonl`), so the tables and figures can be rebuilt without calling any model.

To rerun the model calls, you need an OpenRouter API key. Every script reads it from the environment, and `followup.py` and `compare_models.py` also ask for it when it is not set. **The key is never written to any file**:

```bash
export OPENROUTER_API_KEY='your-key-here'
python3 compare_models.py
```

Hosted models change over time, so rerunning them may not reproduce every score exactly.

## Data sources

All rule texts come from the public [Federal Register API](https://www.federalregister.gov/developers/documentation/api/v1). The two rules in the full pipeline are:

- Department of Homeland Security, *Make PPE in America* final rule, 91 FR 59066, [document 2026-19207](https://www.federalregister.gov/d/2026-19207)
- Department of Energy, *Energy Conservation Standards for Manufactured Housing* (compliance date), 90 FR 28873, [document 2025-12328](https://www.federalregister.gov/d/2025-12328)

The 40-item validation set comes from 19 other final rules across 14 agencies, collected on 7 December 2026.
