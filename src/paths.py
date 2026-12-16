"""Where every data file lives.

Scripts never use bare file names: they call path("name.ext"), which returns
the file's full location inside the repository. This keeps the scripts working
from any folder and keeps the data organised:

    data/rules/          rule texts and parsed corpora
    data/test_items/     synthetic items, worked examples, validation pairs
    data/human_codes/    the human codes
    model_outputs/       model scores and raw responses, one folder per experiment
    results/             final tables and figures (written by analyze_results.py)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LOCATIONS = {
    # rule texts and parsed corpora
    "candidate_rules.json": "data/rules",
    "rules_xml.json": "data/rules",
    "rules_paras.json": "data/rules",
    "followup_texts.json": "data/rules",
    "corpus.json": "data/rules",
    "corpus_multi.json": "data/rules",
    # test items
    "synthetic.json": "data/test_items",
    "anchors.json": "data/test_items",
    "validation_pairs.json": "data/test_items",
    "swapped_pairs.json": "data/test_items",
    # human codes
    "hand_codes.json": "data/human_codes",
    "hand_codes_validation.json": "data/human_codes",
    "hand_codes_cells.json": "data/human_codes",
    # E1-E3: pilot, synthetic items, prompt comparison
    "scored.csv": "model_outputs/e1_e3_pilot_and_prompts",
    "option2_scored.csv": "model_outputs/e1_e3_pilot_and_prompts",
    # E4: full pipeline
    "pipeline_results.csv": "model_outputs/e4_pipeline",
    "pipeline_summary.txt": "model_outputs/e4_pipeline",
    # E5-E7: test-retest, full-document context, one-sentence quotes
    "followup_wholedoc.csv": "model_outputs/e5_e7_followup",
    "followup_sentence.csv": "model_outputs/e5_e7_followup",
    "followup_summary.txt": "model_outputs/e5_e7_followup",
    "followup_raw.jsonl": "model_outputs/e5_e7_followup",
    # E8: four-model comparison
    "compare_validation.csv": "model_outputs/e8_model_comparison",
    "compare_cells.csv": "model_outputs/e8_model_comparison",
    "compare_summary.txt": "model_outputs/e8_model_comparison",
    "compare_raw.jsonl": "model_outputs/e8_model_comparison",
}

RESULTS = ROOT / "results"


def path(name):
    """Full path of a data file, by its file name. Creates the folder if needed."""
    if name not in LOCATIONS:
        raise KeyError(f"{name} is not listed in src/paths.py")
    folder = ROOT / LOCATIONS[name]
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder / name)
