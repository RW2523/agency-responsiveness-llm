# Measuring Agency Responsiveness with Language Models

**How retrieval configuration and model choice shape an LLM measure of federal rulemaking**

Richard Watson Stephen Amudha · DACSS 790T: Large Language Models (Dr. Douglas Rice) · University of Massachusetts Amherst · December 2026

**Paper:** [`paper/Measuring Agency Responsiveness - Final Paper.pdf`](paper/Measuring%20Agency%20Responsiveness%20-%20Final%20Paper.pdf) (also in Word format)
**Repository:** https://github.com/RW2523/agency-responsiveness-llm

---

## Contents

1. [Overview](#overview)
2. [Key findings](#key-findings)
3. [The measure](#the-measure)
4. [How the pipeline works](#how-the-pipeline-works)
5. [The eight experiments](#the-eight-experiments)
6. [Models](#models)
7. [Repository structure](#repository-structure)
8. [Data files in detail](#data-files-in-detail)
9. [Reproducing the results](#reproducing-the-results)
10. [Human coding protocol](#human-coding-protocol)
11. [Limitations](#limitations)
12. [Citation](#citation)
13. [Data sources and licence](#data-sources-and-licence)

---

## Overview

When a U.S. federal agency issues a final rule through notice-and-comment rulemaking, it must explain the basis of the rule and respond to significant objections raised in public comments. Some agencies argue back with reasons; others acknowledge an objection in a sentence and move on. The only public record of this is the preamble of the final rule, which can run from 10 to more than 600 pages.

Language models promise to measure this responsiveness at scale. A typical pipeline cuts each rule into chunks, retrieves the passage most relevant to an objection, and asks a model to score it. Every step involves technical choices that are easy to treat as plumbing.

**Research question.** How sensitive are LLM-based measures of agency responsiveness to the retrieval configuration used to produce them? The project also asks whether the choice of model matters.

**Intended audience.** Social scientists and policy analysts who use, or plan to use, language models to measure features of government documents.

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **High percent agreement can hide a broken measure.** | On the 11-pair pilot, the model agreed with the human codes 81.8% of the time, but scored every pair a 2; Cohen's kappa was exactly 0.000. |
| 2 | **Retrieval configuration changes the score.** | Haiku's score changed with configuration in 6 of 12 rule × category cells. On the six objections actually raised, its mean fell from 1.50–1.67 (fixed-size chunks) to 0.50–0.67 (heading-based chunks); the human mean is 1.83. |
| 3 | **Heading-based chunking produces false zeros.** | The chunker split a comment from its own reply at the line "Response:", and the reply lost the search by a hair (BM25 12.67 against 12.75). All four models then scored a reasoned answer 0. |
| 4 | **The choice of model also moves the measure.** | On 40 human-coded pairs from 19 other rules, kappa ranged from 0.44 (Claude Haiku 4.5) to 0.96 (Gemini 3.8 Flash). |
| 5 | **Some models credit text that answers no one.** | Haiku and GPT-4o credited 3 of 10 replies written to a *different* comment; on the cells, they scored an agency's own cost estimate as a reply to critics. |
| 6 | **Stable is not the same as accurate.** | Gemini changed its score in only 1 of 12 cells across the four chunked configurations, because it scored almost every chunk 0, missing 4–5 real replies. |

The takeaway: what goes into the context window, and which model reads it, are measurement decisions that belong in the methods section, and both need checking against human codes.

## The measure

Each observation is one **rule × objection category**, scored on a three-level rubric:

| Score | Meaning |
|---|---|
| **0** | No discernible discussion of the objection |
| **1** | Acknowledgment without reasoning (notes, accepts, rejects or defers, but gives no grounds) |
| **2** | Reasoned engagement: states the objection and gives grounds for accepting or rejecting it |

Responsiveness is about engagement, not agreement: an agency that explains at length why it rejects an objection is more responsive than one that silently accepts it.

The six objection categories are compliance cost, implementation timeline, definitional ambiguity, evidentiary basis, small-entity burden, and federalism or preemption.

A score of 0 can mean three different things, and the analysis keeps them apart: the objection was **never raised**; it was **raised but ignored**; or the agency answered but the retrieved passage **missed the reply** (a retrieval miss).

## How the pipeline works

```
Federal Register API  ──►  Chunk  ──►  Index  ──►  Retrieve  ──►  Classify  ──►  Verify
   (full-text XML)        2 ways      2 ways     top chunk per     LLM scores     quote matched
                                                   category        0 / 1 / 2      against passage
```

| Stage | Options tested |
|---|---|
| **Chunk** | **Fixed-size**: 512-word windows with a 50-word overlap · **Heading-based**: a new chunk at each line that looks like a heading, capped at 900 words |
| **Index** | **BM25** (k1 = 1.5, b = 0.75) · **TF-IDF** cosine similarity (both in pure Python) |
| **Retrieve** | The single top-ranked chunk for each category, using a fixed keyword query per category (listed in Appendix C of the paper and in `pipeline.py`) |
| **Classify** | A language model at temperature 0 returns SCORE, BASIS (present/absent) and the exact QUOTE it relied on |
| **Verify** | The quote is matched against the passage: *verified*, *not verified*, or *not applicable* (no quote expected) |

Two chunking methods × two retrieval methods give **four configurations**. A fifth input, **full-document context** (the whole rule, no retrieval), is used as a diagnostic comparison.

## The eight experiments

| # | Question | Inputs | Model(s) | Script | Result |
|---|---|---|---|---|---|
| E1 | Does the classifier match hand codes without retrieval? | 11 DHS pairs | Haiku 4.5 | `src/run_openrouter.py` | 81.8% agreement, kappa 0.000 |
| E2 | Can it tell the levels apart at all? | 9 synthetic items at known levels | Haiku 4.5 | `src/run_openrouter.py` | Kappa 0.333; every error scored too high |
| E3 | Do decision rules or worked examples fix it? | 17 items × 3 prompts | Haiku 4.5 | `src/run_option2.py` | Kappa 0.083 (rules), 0.410 (basic), 0.786 (worked examples) |
| E4 | Does retrieval configuration change the score? | 2 rules × 6 categories × 4 configurations = 48 | Haiku 4.5 | `src/pipeline.py` | Score differs in 6 of 12 cells |
| E5 | Is that difference run-to-run noise? | The same 48, two weeks later | Haiku 4.5 | `src/followup.py` | 48 of 48 identical |
| E6 | What are the zeros? | 12 cells with full-document context | Haiku 4.5 | `src/followup.py` | 4 of 20 zeros confirmed as retrieval misses |
| E7 | Do longer quotes push scores up? | The same 48, quotes limited to one sentence | Haiku 4.5 | `src/followup.py` | 5 of 48 changed, all upward: not supported |
| E8 | Does the choice of model matter? | 40 validation items + 12 cells × 5 inputs | 4 models | `src/compare_models.py` | Kappa 0.44–0.96; 4–10 of 12 cells correct |

In the class presentation, the two parts of E8 are called **Experiment A** (the 40-item validation set: scoring only) and **Experiment B** (the 12 cells under five inputs: the full pipeline).

## Models

All models were called through the [OpenRouter](https://openrouter.ai) API at temperature 0. The identifiers below are copied from the saved API logs.

| Model | OpenRouter identifier | Developer | Weights | Role |
|---|---|---|---|---|
| Claude Haiku 4.5 | `anthropic/claude-haiku-4.5` | Anthropic | Closed | Baseline classifier (E1–E8) |
| GPT-4o | `openai/gpt-4o` | OpenAI | Closed | Classifier (E8) |
| Gemini 3.8 Flash | `google/gemini-3.8-flash` | Google | Closed | Classifier (E8) |
| Qwen4-35B-A3B | `qwen/qwen4-35b-a3b:tee` | Alibaba | Open (Apache-2.0) | Classifier (E8) |
| Claude Sonnet 4.5 | `anthropic/claude-sonnet-4.5` | Anthropic | Closed | Generator of synthetic test items (E2–E3) |

The model comparison ran on 7 December 2026. Experiments E5–E8 together cost under $2 in API fees.

## Repository structure

```
agency-responsiveness-llm/
├── README.md
├── requirements.txt                  matplotlib (figures only)
│
├── src/                              all code
│   ├── paths.py                      where every data file lives (one place to change)
│   ├── run_openrouter.py             E1–E2  pilot + synthetic items
│   ├── run_option2.py                E3     prompt comparison; defines the pair prompt
│   ├── pipeline.py                   E4     acquire, chunk, index, retrieve, classify, verify
│   ├── followup.py                   E5–E7  test-retest, full-document context, one-sentence quotes
│   ├── collect_rules.py              validation corpus: search the Federal Register
│   ├── fetch_xml.py                  validation corpus: download full-text XML
│   ├── parse_rules.py                validation corpus: numbered paragraphs
│   ├── make_validation_pairs.py      30 real comment–reply pairs
│   ├── make_swapped_pairs.py         10 constructed non-answers
│   ├── compare_models.py             E8     four-model comparison
│   ├── retry_unparsed.py             E8     re-asks two Qwen answers that ran out of tokens
│   └── analyze_results.py            tables, bootstrap intervals and figures → results/
│
├── data/
│   ├── rules/                        rule texts and parsed corpora
│   │   ├── corpus.json                   pilot rule (DHS) and its 11 pairs
│   │   ├── corpus_multi.json             the two pipeline rules, parsed
│   │   ├── followup_texts.json           full text of the two pipeline rules
│   │   ├── candidate_rules.json          33 validation-corpus rules
│   │   ├── rules_xml.json                full-text XML of 35 rules
│   │   └── rules_paras.json              the same rules as numbered paragraphs
│   ├── test_items/
│   │   ├── synthetic.json                15 generated responses (9 at known levels)
│   │   ├── anchors.json                  worked examples for the pair prompt
│   │   ├── validation_pairs.json         30 real comment–reply pairs (V01–V30)
│   │   └── swapped_pairs.json            10 constructed non-answers (Z01–Z10)
│   └── human_codes/
│       ├── hand_codes.json               11 pilot pairs
│       ├── hand_codes_validation.json    40 validation items
│       ├── hand_codes_cells.json         12 rule × category cells
│       └── Coding sheet - responsiveness.xlsx
│
├── model_outputs/                    model scores and raw responses, by experiment
│   ├── e1_e3_pilot_and_prompts/          scored.csv, option2_scored.csv
│   ├── e4_pipeline/                      pipeline_results.csv, pipeline_summary.txt
│   │   └── first_run/                    the first pipeline run, kept for comparison
│   ├── e5_e7_followup/                   followup_*.csv, followup_summary.txt, followup_raw.jsonl
│   └── e8_model_comparison/              compare_*.csv, compare_summary.txt, compare_raw.jsonl, expB_dataset.json
│
├── results/                          final tables, figures and results_summary.md
├── paper/                            final research paper (PDF and Word)
└── reports/                          earlier course assignments and the project dossier
```

Scripts never use bare file names: they ask `src/paths.py` where each file lives, so they work from any folder. To move a file, change its entry in `paths.py`.

## Data files in detail

### Rule texts and corpora (`data/rules/`)

| File | Contents |
|---|---|
| `corpus.json` | The pilot rule (DHS, Make PPE in America): metadata and its 11 comment–response pairs (`units`) |
| `corpus_multi.json` | The two rules used in the full pipeline, with parsed comment–response units and parser diagnostics |
| `followup_texts.json` | Full plain text of the two pipeline rules, keyed by Federal Register document number |
| `candidate_rules.json` | 33 final rules from 18 agencies found by agency-filtered search (title, agency, citation, pages, date, URL, commenter mentions, text) |
| `rules_xml.json` | Full-text XML of the 33 candidates plus the 2 pipeline rules (35 in all) |
| `rules_paras.json` | The same 35 rules as numbered paragraphs (`k`: H heading or P paragraph, `t`: text, `n`: number). These are the paragraph numbers used in the hand codes. |

### Test items (`data/test_items/`)

| File | Contents |
|---|---|
| `synthetic.json` | 15 agency responses written by Claude Sonnet 4.5: 6 with no target level and 9 written at known levels (three each of 0, 1, 2), with generator, temperature and date |
| `anchors.json` | The three worked examples used in the pair prompt |
| `validation_pairs.json` | 30 real comment–reply pairs (V01–V30) from 19 rules, with paragraph numbers, URL and a sampling note |
| `swapped_pairs.json` | 10 constructed non-answers (Z01–Z10): a real comment paired with a real reply written to a different comment in the same rule; correct score 0 by design |

### Human codes (`data/human_codes/`)

| File | Contents |
|---|---|
| `hand_codes.json` | Codes for the 11 pilot pairs, with the rubric and notes; recorded before any model run |
| `hand_codes_validation.json` | Codes for the 40 validation items (`unit_id`, `code`, `item_type`) |
| `hand_codes_cells.json` | Codes for the 12 cells: whether the objection was raised, the highest and lowest code among raising comments, and the paragraph numbers of each comment |

### Model outputs (`model_outputs/`, one folder per experiment)

| File | Rows | Contents |
|---|---|---|
| `scored.csv` | 26 | E1–E2: 15 synthetic + 11 real items with intended level, model score and quote |
| `option2_scored.csv` | 51 | E3: 17 items × 3 prompt conditions |
| `pipeline_results.csv` | 48 | E4: rule, category, configuration, retrieved chunk, retrieval score, passage length, score, basis, verification, quote |
| `first_run/run1_pipeline_results.csv` | 72 | First pipeline run (three rules), kept for comparison with its corpus and summary |
| `followup_wholedoc.csv` | 12 | E6: scores with full-document context |
| `followup_sentence.csv` | 96 | E5 and E7: the 48 passages under the original and the one-sentence prompt, with retry and quote-length details |
| `compare_validation.csv` | 160 | E8: 4 models × 40 validation items, with human code, score and quote verification |
| `compare_cells.csv` | 240 | E8: 4 models × 12 cells × 5 inputs, with human code, score, basis, verification and quote |
| `compare_raw.jsonl`, `followup_raw.jsonl` | 402, 122 | Every raw model response with model identifier, temperature and timestamp |
| `expB_dataset.json` | 60 | The 12 cells × 5 inputs of E8 with the search query, the retrieved passage and every model's score and quote, for browsing |

### Results (`results/`)

| File | Contents |
|---|---|
| `results/results_summary.md` | Every number used in the paper and the slides |
| `results/table_validation.csv` | Per model: kappa and weighted kappa with 95% bootstrap intervals, recall by level, over- and under-scoring, non-answers credited |
| `results/table_cells.csv` | Per model and input: cells matching the human code, false credit, missed, wrong level |
| `results/fig1_validation_kappa.png` | Kappa with 95% intervals on the 40 validation items |
| `results/fig2_cell_outcomes.png` | Outcomes on the 12 cells by model and input |
| `results/fig3_cell_grid.png` | Every cell, model and input against the human code |

## Reproducing the results

### Requirements

Python 3.10 or later. All code uses the standard library only, except `src/analyze_results.py`, which needs matplotlib for the figures. Run the commands from the repository folder (the scripts also work from anywhere else).

```bash
git clone https://github.com/RW2523/agency-responsiveness-llm.git
cd agency-responsiveness-llm
pip install -r requirements.txt
```

### Rebuild every table and figure (no API calls, no key)

```bash
python3 src/analyze_results.py
```

This reads the saved model outputs and rewrites everything in `results/`. Because every model response is cached, the paper's numbers can be checked without calling any model.

### Rebuild the validation corpus (free, no key)

```bash
python3 src/collect_rules.py         # → candidate_rules.json
python3 src/fetch_xml.py             # → rules_xml.json
python3 src/parse_rules.py           # → rules_paras.json
python3 src/make_validation_pairs.py # → validation_pairs.json
python3 src/make_swapped_pairs.py    # → swapped_pairs.json
```

### Rerun the model calls (needs an OpenRouter key)

```bash
export OPENROUTER_API_KEY='your-key-here'

python3 src/run_openrouter.py    # E1–E2
python3 src/run_option2.py       # E3
python3 src/pipeline.py          # E4
python3 src/followup.py          # E5–E7
python3 src/compare_models.py    # E8
python3 src/retry_unparsed.py    # E8: re-asks the two Qwen answers that ran out of tokens
python3 src/analyze_results.py   # tables and figures
```

Every script reads the key from the environment; `src/followup.py` and `src/compare_models.py` also ask for it when it is not set. **The key is never written to any file.** Those two scripts reuse cached responses, so an interrupted run resumes where it stopped.

Hosted models change over time, so a fresh run may not reproduce every score exactly. The cached responses are the record of the reported results.

## Human coding protocol

- All codes were made by one coder (the author), **before** any model was run on the item, so that the codes could not drift toward model output.
- Items were coded one at a time, without seeing any model score.
- **Decision rule:** a bare "outside the scope" counts as 1; "outside the scope, because the guidance only covers X" counts as 2, since a stated reason is a ground.
- **Cells:** for each rule and category, I first decided whether any commenter raised that objection. An agency's own cost or small-business analysis with no commenter objecting counts as *not raised* (score 0). Where several comments raised one category, the cell takes the highest code; the lowest is kept in the data.
- **Validation set:** the 30 real pairs were chosen purposively to cover the scale (23 twos, 7 ones). Real level-0 replies are rare, so 10 constructed non-answers were added and confirmed as 0. The set covers all three levels; it is not an estimate of how often each level occurs.

## Limitations

- **Small samples:** 12 cells and 40 validation items, so intervals are wide (Haiku's kappa: 0.23–0.64). Model rankings are descriptive, not tested differences, and the item-level bootstrap ignores clustering of pairs within rules.
- **Two pipeline rules:** the parser accepted 2 of 24 candidates, because most agencies answer comments in prose rather than labelled sections. The results show that these problems exist, not how common they are.
- **One coder:** every agreement figure is with the author's codes.
- **Prompt wording:** the pipeline prompt asks whether a category is *discussed*, not whether a commenter *raised* it, which may inflate false credit.
- **Worked examples** come from the DHS pilot rule, so the DHS cells are not fully independent of the prompt; the 40 validation items come from other rules.
- **Model drift:** hosted models change; results are tied to the logged identifiers and run dates.

See section 6 of the paper for the full list.

## Citation

```bibtex
@misc{amudha2026responsiveness,
  author = {Amudha, Richard Watson Stephen},
  title  = {Measuring Agency Responsiveness with Language Models: How Retrieval Configuration and Model Choice Shape an {LLM} Measure of Federal Rulemaking},
  year   = {2026},
  note   = {Final project, DACSS 790T: Large Language Models, University of Massachusetts Amherst},
  url    = {https://github.com/RW2523/agency-responsiveness-llm}
}
```

## Data sources and licence

All rule texts come from the public [Federal Register API](https://www.federalregister.gov/developers/documentation/api/v1). The two rules in the full pipeline are:

- Department of Homeland Security, *Make PPE in America* final rule, 91 FR 59066, [document 2026-19207](https://www.federalregister.gov/d/2026-19207)
- Department of Energy, *Energy Conservation Standards for Manufactured Housing* (compliance date), 90 FR 28873, [document 2025-12328](https://www.federalregister.gov/d/2025-12328)

The validation set draws on 19 further final rules across 14 agencies, collected on 7 December 2026; their document numbers and links are in `validation_pairs.json` and `candidate_rules.json`.

Federal Register documents are works of the U.S. government. No licence has yet been chosen for the code in this repository; please contact the author before reusing it.
