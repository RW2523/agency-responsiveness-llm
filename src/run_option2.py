#!/usr/bin/env python3
"""
DACSS 790T - Assignment Seven, Option 2 (Experimenting with Retrieval).
Self-contained runner for OpenRouter. Standard library only.

Needs corpus.json, hand_codes.json and synthetic.json (from the Option 1 run)
in the same folder.

    export OPENROUTER_API_KEY='sk-or-v1-...'
    python3 run_option2.py

WHAT IT DOES
  The same coding task is run three times over an identical set of 17 items.
  Only the prompt changes.

    A  basic          the unchanged Assignment Six prompt
    B  anchored       the same prompt plus three worked examples supplied as
                      additional context, one at each level
    C  decision rules the Assignment Six revised prompt, which stated rules
                      instead of showing examples

  Test items (17):
    9 synthetic responses from the Option 1 run, built at known levels
      (source comments: units 1, 8, 11)
    8 real DHS responses with hand codes (units 2, 4, 6, 7, 9 and 1, 8, 11)

  Anchors are drawn ONLY from units held out of the test set:
    level 2  real response, unit 5   (hand-coded 2)
    level 1  real response, unit 10  (hand-coded 1)
    level 0  generated here from unit 3's comment, because the real corpus
             contains no level 0 - which is itself the finding from Option 1

Writes anchors.json and option2_scored.csv, then prints a summary to paste back.
"""

import os, sys, csv, json, re, time, urllib.request, urllib.error
from paths import path

API = "https://openrouter.ai/api/v1"
RUN_DATE = time.strftime("%Y-%m-%d")
CLS_TEMPERATURE = 0.0
CLS_MAX_TOKENS = 350
GEN_TEMPERATURE = 1.0
GEN_MAX_TOKENS = 400

GEN_PREFS = ["anthropic/claude-sonnet-4.5", "anthropic/claude-sonnet-4"]
CLS_PREFS = ["anthropic/claude-haiku-4.5", "anthropic/claude-3.5-haiku"]

ANCHOR_L2_UNIT, ANCHOR_L1_UNIT, ANCHOR_L0_COMMENT_UNIT = 5, 10, 3
HELD_OUT = {ANCHOR_L2_UNIT, ANCHOR_L1_UNIT, ANCHOR_L0_COMMENT_UNIT}

L0_GEN = """You are drafting the agency's response to a public comment, as it would appear in the "Discussion of Public Comments" section of a U.S. federal final rule.

The rule is the Department of Homeland Security's implementation of the Make PPE in America Act.

PUBLIC COMMENT:
{comment}

Write the passage DHS would publish in response. Match the register of federal rulemaking prose: third person, no bullet points, no headings. Between 60 and 110 words.

Constraint: the passage must address a different issue entirely and must never mention what this commenter asked for. Write it as though the agency overlooked this request while answering something else from the same letter.
Output only the response passage. No preamble, no commentary."""

# Condition A - verbatim from Assignment Six.
PROMPT_A = """You are coding U.S. federal rulemaking documents for a research project on agency responsiveness.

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

# Condition B - identical rubric, with retrieved worked examples inserted.
PROMPT_B = """You are coding U.S. federal rulemaking documents for a research project on agency responsiveness.

RUBRIC - score how responsive the agency was to the objection:
0 = no discernible discussion of the objection
1 = acknowledgment without reasoning
2 = reasoned engagement: states the objection and gives grounds for accepting or rejecting it

WORKED EXAMPLES from other rulemaking documents, each already scored:

{anchors}
Now score the following case using the same standard.

COMMENT (the objection raised by the public):
{comment}

AGENCY RESPONSE (the only text you may use to assign a score):
{response}

Output exactly two lines and nothing else:
SCORE: <0, 1, or 2>
QUOTE: <the exact sentence from the agency response you relied on>"""

# Condition C - verbatim from the Assignment Six revised prompt.
PROMPT_C = """You are coding U.S. federal rulemaking documents for a research project on agency responsiveness.

Score how responsive the agency was to the specific thing the commenter asked for.

0 = the agency does not discuss this objection at all.
1 = the agency acknowledges, dismisses, or states a position, but does not give grounds
    that address what the commenter actually requested.
2 = the agency engages the substance of the request and gives grounds for accepting or
    rejecting it.

Decision rules:
- Declining because the request is outside the rule's scope, or because a statute is
  silent on the topic, is a jurisdictional answer, not engagement with the merits.
  Score 1 unless the agency also addresses the substance of what was asked.
- Restating what the agency already does, without addressing the specific change the
  commenter proposed, is score 1.
- Length is not evidence of engagement. A long passage that never reaches the
  commenter's actual request is score 1.

COMMENT (the objection raised by the public):
{comment}

AGENCY RESPONSE (the only text you may use to assign a score):
{response}

Output exactly three lines and nothing else:
ASKED: <in one sentence, what the commenter specifically requested>
SCORE: <0, 1, or 2>
QUOTE: <the exact sentence from the agency response you relied on>"""

ANCHOR_FMT = """--- EXAMPLE scored {level} ---
COMMENT: {comment}
AGENCY RESPONSE: {response}
SCORE: {level}
WHY: {why}

"""

WHY = {
    2: "The agency states what was asked and gives grounds for its decision.",
    1: "The agency states a position on the request but supplies no grounds for it.",
    0: "The passage never reaches what this commenter asked for; it answers something else.",
}


def _req(path, key, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(f"{API}{path}", data=data, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "X-Title": "DACSS790T-A7-Option2"})
    with urllib.request.urlopen(r, timeout=120) as resp:
        return json.loads(resp.read())


def resolve(key):
    try:
        ids = {m["id"] for m in _req("/models", key).get("data", [])}
    except Exception:
        return GEN_PREFS[0], CLS_PREFS[0]
    def pick(prefs):
        for p in prefs:
            if p in ids:
                return p
        return prefs[0]
    return pick(GEN_PREFS), pick(CLS_PREFS)


def chat(key, model, prompt, temperature, max_tokens):
    payload = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": prompt}]}
    last = None
    for attempt in range(4):
        try:
            return _req("/chat/completions", key, payload)["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode()[:300]}"
            if e.code in (400, 401, 403, 404):
                sys.exit(f"Fatal: {last}")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    sys.exit(f"Gave up. Last error: {last}")


def normalize(s):
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", s.strip().strip('"').strip()).lower()


def parse(raw):
    m = re.search(r"SCORE:\s*([012])", raw)
    q = re.search(r"QUOTE:\s*(.+)", raw, re.S)
    return (int(m.group(1)) if m else None,
            q.group(1).strip().replace("\n", " ") if q else "")


def kappa(a, b, cats=(0, 1, 2)):
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return po, 0.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY first.")
    for f in (path("corpus.json"), path("hand_codes.json"), path("synthetic.json")):
        if not os.path.exists(f):
            sys.exit(f"Missing {f} - run the Option 1 script in this folder first.")

    corpus = json.load(open(path("corpus.json")))
    units = {u["unit_id"]: u for u in corpus["units"]}
    hand = {c["unit_id"]: c["code"] for c in json.load(open(path("hand_codes.json")))["codes"]}
    syn = json.load(open(path("synthetic.json")))

    gen_model, cls_model = resolve(key)
    print(f"generator : {gen_model}\nclassifier: {cls_model}\n")

    # --- anchors ---------------------------------------------------------
    print("Building anchors (held out of the test set)...")
    l0_src = units[ANCHOR_L0_COMMENT_UNIT]
    l0_text = chat(key, gen_model, L0_GEN.format(comment=l0_src["comment"]),
                   GEN_TEMPERATURE, GEN_MAX_TOKENS)
    anchors = [
        {"level": 2, "source": f"real unit {ANCHOR_L2_UNIT} ({units[ANCHOR_L2_UNIT]['heading']})",
         "comment": units[ANCHOR_L2_UNIT]["comment"], "response": units[ANCHOR_L2_UNIT]["response"]},
        {"level": 1, "source": f"real unit {ANCHOR_L1_UNIT} ({units[ANCHOR_L1_UNIT]['heading']})",
         "comment": units[ANCHOR_L1_UNIT]["comment"], "response": units[ANCHOR_L1_UNIT]["response"]},
        {"level": 0, "source": f"generated from unit {ANCHOR_L0_COMMENT_UNIT}'s comment",
         "comment": l0_src["comment"], "response": l0_text},
    ]
    json.dump({"run_date": RUN_DATE, "generator_model": gen_model, "anchors": anchors},
              open(path("anchors.json"), "w"), indent=1)
    anchor_block = "".join(
        ANCHOR_FMT.format(level=a["level"], comment=a["comment"],
                          response=a["response"], why=WHY[a["level"]])
        for a in sorted(anchors, key=lambda a: -a["level"]))
    print(f"  anchor block: {len(anchor_block.split())} words\n")

    # --- test items ------------------------------------------------------
    items = []
    for e in syn["examples"]:
        if e["stage"] == 2:
            items.append({"item_id": e["example_id"], "kind": "synthetic",
                          "true_level": e["intended_level"], "comment": e["comment"],
                          "response": e["synthetic_response"]})
    for u in corpus["units"]:
        if u["unit_id"] in HELD_OUT:
            continue
        items.append({"item_id": f"REAL-u{u['unit_id']}", "kind": "real",
                      "true_level": hand[u["unit_id"]], "comment": u["comment"],
                      "response": u["response"]})
    print(f"test items: {len(items)} "
          f"({sum(1 for i in items if i['kind']=='synthetic')} synthetic, "
          f"{sum(1 for i in items if i['kind']=='real')} real)\n")

    conditions = [("A_basic", PROMPT_A), ("B_anchored", PROMPT_B), ("C_rules", PROMPT_C)]
    rows = []
    for cname, tmpl in conditions:
        print(f"--- condition {cname} ---")
        for it in items:
            p = tmpl.format(comment=it["comment"], response=it["response"],
                            anchors=anchor_block) if "{anchors}" in tmpl else \
                tmpl.format(comment=it["comment"], response=it["response"])
            raw = chat(key, cls_model, p, CLS_TEMPERATURE, CLS_MAX_TOKENS)
            score, quote = parse(raw)
            rows.append({"condition": cname, "item_id": it["item_id"], "kind": it["kind"],
                         "true_level": it["true_level"], "model_score": score,
                         "correct": int(score == it["true_level"]),
                         "classifier_model": cls_model, "temperature": CLS_TEMPERATURE,
                         "run_date": RUN_DATE, "quote": quote,
                         "verify_normalized": int(bool(normalize(quote))
                                                  and normalize(quote) in normalize(it["response"]))})
            print(f"  {it['item_id']:14s} true={it['true_level']} model={score} "
                  f"verified={rows[-1]['verify_normalized']}")
        print()

    with open(path("option2_scored.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("=" * 60)
    print("PASTE EVERYTHING BELOW THIS LINE BACK INTO THE CHAT")
    print("=" * 60)
    print(f"run_date={RUN_DATE} classifier={cls_model} generator={gen_model}")
    print(f"anchor_block_words={len(anchor_block.split())} test_items={len(items)}")
    for cname, _ in conditions:
        sub = [r for r in rows if r["condition"] == cname]
        for subset in ("synthetic", "real", "all"):
            ss = sub if subset == "all" else [r for r in sub if r["kind"] == subset]
            a = [int(r["true_level"]) for r in ss]; b = [int(r["model_score"]) for r in ss]
            po, k = kappa(a, b)
            d = {}
            for v in b:
                d[v] = d.get(v, 0) + 1
            errs = [(x, y) for x, y in zip(a, b) if x != y]
            up = sum(1 for x, y in errs if y > x); dn = len(errs) - up
            print(f"\n[{cname} / {subset}] n={len(ss)} correct={sum(r['correct'] for r in ss)}/{len(ss)} "
                  f"({po:.1%}) kappa={k:.3f}")
            print(f"   scores {dict(sorted(d.items()))} | errors up={up} down={dn}")
            if subset == "synthetic":
                for lvl in (0, 1, 2):
                    g = [int(r["model_score"]) for r in ss if int(r["true_level"]) == lvl]
                    if g:
                        print(f"   true {lvl}: model gave {g}")
        v = sum(r["verify_normalized"] for r in sub)
        print(f"   verification: {v}/{len(sub)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
