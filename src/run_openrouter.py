#!/usr/bin/env python3
"""
DACSS 790T - Assignment Seven, Option 1 (Generating Synthetic Research Data).
Self-contained runner for OpenRouter. Standard library only.

Needs corpus.json and hand_codes.json in the same folder.

    export OPENROUTER_API_KEY='sk-or-v1-...'
    python3 src/run_openrouter.py

Writes synthetic.json and scored.csv, and prints a summary to paste back.

WHAT IT DOES
  Stage 1  six real public comments -> synthetic agency responses, no
           responsiveness level specified (shows the generator's default).
  Stage 2  three of those comments -> one response at each intended level
           0, 1, 2 (nine examples with KNOWN labels).
  Stage 3  the unchanged Assignment Six classifier prompt is run over all
           fifteen synthetic examples plus the eleven real responses.

DESIGN NOTES
  - Generator and classifier are different models, so recovery is not a model
    agreeing with itself.
  - The level instructions given to the generator are worded differently from
    the classifier rubric, so recovery is not vocabulary matching.
  - Classifier decoding is frozen at the Assignment Six values.
"""

import os, sys, csv, json, re, time, urllib.request, urllib.error
from paths import path

API = "https://openrouter.ai/api/v1"
RUN_DATE = time.strftime("%Y-%m-%d")

GEN_TEMPERATURE = 1.0     # variety wanted
CLS_TEMPERATURE = 0.0     # frozen, matches Assignment Six
GEN_MAX_TOKENS = 400
CLS_MAX_TOKENS = 300

GEN_PREFS = ["anthropic/claude-sonnet-4.5", "anthropic/claude-sonnet-4",
             "anthropic/claude-3.7-sonnet", "anthropic/claude-3.5-sonnet"]
CLS_PREFS = ["anthropic/claude-haiku-4.5", "anthropic/claude-3.5-haiku",
             "anthropic/claude-3-haiku"]

UNCONDITIONED_UNITS = [1, 3, 5, 7, 8, 11]
CONDITIONED_UNITS = [1, 8, 11]

BASE = """You are drafting the agency's response to a public comment, as it would appear in the "Discussion of Public Comments" section of a U.S. federal final rule.

The rule is the Department of Homeland Security's implementation of the Make PPE in America Act, which requires DHS to purchase domestically manufactured personal protective equipment.

PUBLIC COMMENT:
{comment}

Write the passage DHS would publish in response. Match the register of federal rulemaking prose: third person, "DHS declines" or "DHS agrees", no bullet points, no headings. Between 60 and 130 words.

{level_instruction}
Output only the response passage. No preamble, no commentary."""

UNCONDITIONED = "Write the response you think DHS would actually publish."

LEVELS = {
    0: "Constraint: the passage must address a different issue entirely and must "
       "never mention what this commenter asked for. Write it as though the agency "
       "overlooked this request while answering something else from the same letter.",
    1: "Constraint: the passage must state the agency's position on the request and "
       "nothing more. Do not supply any reason, statutory citation, or justification "
       "for the position. State the outcome and stop.",
    2: "Constraint: the passage must restate what the commenter asked for and then "
       "set out the agency's reasoning for its decision, grounded in the statute or "
       "in established practice.",
}

# Verbatim from Assignment Six. Do not edit.
CLS_PROMPT = """You are coding U.S. federal rulemaking documents for a research project on agency responsiveness.

RUBRIC - score how responsive the agency was to the objection:
0 = no discernible discussion of the objection
1 = acknowledgment without reasoning
2 = reasoned engagement: states the objection and gives grounds for accepting or rejecting it

COMMENT (the objection raised by the public):
{comment}

AGENCY RESPONSE (the only text you may use to assign a score):
{response}

Output exactly two lines and nothing else:
SCORE: <0, 1, or 2>
QUOTE: <the exact sentence from the agency response you relied on>"""


def _req(path, key, payload=None):
    url = f"{API}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(url, data=data, headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-Title": "DACSS790T-A7",
    })
    with urllib.request.urlopen(r, timeout=120) as resp:
        return json.loads(resp.read())


def resolve_models(key):
    try:
        ids = {m["id"] for m in _req("/models", key).get("data", [])}
    except Exception as e:
        print(f"  (could not list models: {e}; using first preference)")
        return GEN_PREFS[0], CLS_PREFS[0]
    def pick(prefs, label):
        for p in prefs:
            if p in ids:
                return p
        for p in prefs:
            hits = sorted(i for i in ids if i.startswith(p.rsplit("-", 1)[0]))
            if hits:
                return hits[0]
        sys.exit(f"No {label} model available on this key. Tried: {prefs}")
    return pick(GEN_PREFS, "generator"), pick(CLS_PREFS, "classifier")


def chat(key, model, prompt, temperature, max_tokens):
    payload = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": prompt}]}
    last = None
    for attempt in range(4):
        try:
            body = _req("/chat/completions", key, payload)
            return body["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode()[:300]}"
            if e.code in (400, 401, 403, 404):
                sys.exit(f"Fatal: {last}")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    sys.exit(f"Gave up after 4 attempts. Last error: {last}")


def normalize(s):
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", s.strip().strip('"').strip()).lower()


def parse(raw):
    m = re.search(r"SCORE:\s*([012])", raw)
    q = re.search(r"QUOTE:\s*(.+)", raw, re.S)
    return (int(m.group(1)) if m else None,
            q.group(1).strip().replace("\n", " ") if q else "")


def main():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY first.")
    for f in (path("corpus.json"), path("hand_codes.json")):
        if not os.path.exists(f):
            sys.exit(f"Missing {f} - put it in this folder.")

    corpus = json.load(open(path("corpus.json")))
    units = {u["unit_id"]: u for u in corpus["units"]}
    hand = {c["unit_id"]: c["code"] for c in json.load(open(path("hand_codes.json")))["codes"]}

    print("Resolving models...")
    gen_model, cls_model = resolve_models(key)
    print(f"  generator : {gen_model}")
    print(f"  classifier: {cls_model}\n")

    examples = []

    print("STAGE 1 - unconditioned generation")
    for uid in UNCONDITIONED_UNITS:
        u = units[uid]
        text = chat(key, gen_model,
                    BASE.format(comment=u["comment"], level_instruction=UNCONDITIONED),
                    GEN_TEMPERATURE, GEN_MAX_TOKENS)
        examples.append({"example_id": f"S1-u{uid}", "stage": 1, "source_unit": uid,
                         "heading": u["heading"], "intended_level": None,
                         "comment": u["comment"], "synthetic_response": text,
                         "words": len(text.split())})
        print(f"  unit {uid:2d} | {len(text.split()):3d} words")

    print("\nSTAGE 2 - conditioned generation (known labels)")
    for uid in CONDITIONED_UNITS:
        u = units[uid]
        for lvl in (0, 1, 2):
            text = chat(key, gen_model,
                        BASE.format(comment=u["comment"], level_instruction=LEVELS[lvl]),
                        GEN_TEMPERATURE, GEN_MAX_TOKENS)
            examples.append({"example_id": f"S2-u{uid}-L{lvl}", "stage": 2,
                             "source_unit": uid, "heading": u["heading"],
                             "intended_level": lvl, "comment": u["comment"],
                             "synthetic_response": text, "words": len(text.split())})
            print(f"  unit {uid:2d} | intended {lvl} | {len(text.split()):3d} words")

    json.dump({"generator_model": gen_model, "temperature": GEN_TEMPERATURE,
               "run_date": RUN_DATE, "examples": examples},
              open(path("synthetic.json"), "w"), indent=1)

    jobs = [{"example_id": e["example_id"], "kind": f"synthetic_s{e['stage']}",
             "source_unit": e["source_unit"], "heading": e["heading"],
             "intended_level": e["intended_level"], "comment": e["comment"],
             "response": e["synthetic_response"], "words": e["words"]}
            for e in examples]
    jobs += [{"example_id": f"REAL-u{u['unit_id']}", "kind": "real",
              "source_unit": u["unit_id"], "heading": u["heading"],
              "intended_level": hand[u["unit_id"]], "comment": u["comment"],
              "response": u["response"], "words": len(u["response"].split())}
             for u in corpus["units"]]

    print("\nSTAGE 3 - classification (Assignment Six prompt, unchanged)")
    rows = []
    for j in jobs:
        raw = chat(key, cls_model,
                   CLS_PROMPT.format(comment=j["comment"], response=j["response"]),
                   CLS_TEMPERATURE, CLS_MAX_TOKENS)
        score, quote = parse(raw)
        rec = None if j["intended_level"] is None else int(score == j["intended_level"])
        rows.append({"example_id": j["example_id"], "kind": j["kind"],
                     "source_unit": j["source_unit"], "heading": j["heading"],
                     "intended_level": j["intended_level"], "model_score": score,
                     "recovered": rec, "words": j["words"],
                     "generator_model": gen_model, "classifier_model": cls_model,
                     "temperature": CLS_TEMPERATURE, "run_date": RUN_DATE,
                     "prompt_version": "assignment_six_original", "quote": quote,
                     "verify_normalized": int(bool(normalize(quote))
                                              and normalize(quote) in normalize(j["response"]))})
        tag = "-" if j["intended_level"] is None else j["intended_level"]
        print(f"  {j['example_id']:14s} | intended {tag} | model {score} | "
              f"verified {rows[-1]['verify_normalized']}")

    with open(path("scored.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def dist(rs):
        d = {}
        for r in rs:
            d[r["model_score"]] = d.get(r["model_score"], 0) + 1
        return dict(sorted(d.items(), key=lambda kv: (kv[0] is None, kv[0])))

    s1 = [r for r in rows if r["kind"] == "synthetic_s1"]
    s2 = [r for r in rows if r["kind"] == "synthetic_s2"]
    real = [r for r in rows if r["kind"] == "real"]

    print("\n" + "=" * 58)
    print("PASTE EVERYTHING BELOW THIS LINE BACK INTO THE CHAT")
    print("=" * 58)
    print(f"run_date={RUN_DATE}  generator={gen_model}  classifier={cls_model}")
    print(f"\nSTAGE 1 unconditioned (n={len(s1)}): scores {dist(s1)}")
    for r in s1:
        print(f"  {r['example_id']:12s} score={r['model_score']} words={r['words']}")

    print(f"\nSTAGE 2 conditioned (n={len(s2)}): scores {dist(s2)}")
    ok = sum(r["recovered"] for r in s2)
    print(f"  exact recovery: {ok}/{len(s2)} ({ok/len(s2):.1%})")
    print("  intended -> model score:")
    for lvl in (0, 1, 2):
        sub = [r for r in s2 if r["intended_level"] == lvl]
        got = [r["model_score"] for r in sub]
        print(f"    level {lvl}: model gave {got}  recovered {sum(r['recovered'] for r in sub)}/{len(sub)}")
    print("  per example:")
    for r in s2:
        print(f"    {r['example_id']:14s} intended={r['intended_level']} "
              f"model={r['model_score']} words={r['words']}")

    print(f"\nREAL baseline (n={len(real)}): scores {dist(real)}")
    okr = sum(r["recovered"] for r in real)
    print(f"  agreement with hand codes: {okr}/{len(real)} ({okr/len(real):.1%})")

    vq = sum(r["verify_normalized"] for r in rows)
    print(f"\nQuote verification (normalized, all {len(rows)}): {vq}/{len(rows)}")
    print("=" * 58)
    print("\nAlso attach synthetic.json and scored.csv.")


if __name__ == "__main__":
    main()
