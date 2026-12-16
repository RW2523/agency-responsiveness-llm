#!/usr/bin/env python3
"""
DACSS 790T - follow-up experiments for the final paper (December 2026).

Same two rules, same six categories, same four configurations, same model
and anchored prompt as Assignment Eight (pipeline.py). Two experiments:

  A  Whole-document scoring (12 calls).
     Each rule x category is scored once with the ENTIRE rule as the passage.
     Set against the Assignment Eight scores, this separates two kinds of zero:
        retrieval miss      the whole-document call finds the category and
                            scores it 1 or 2, but the retrieved chunk scored 0
        absent in document  the whole-document call finds nothing either
     It also checks whether each configuration's retrieved chunk contained
     the passage the whole-document call relied on (a retrieval hit rate).
     The whole-document score is a model judgement, not ground truth.

  B  Single-sentence quotes (96 calls, plus retries).
     The 48 cells are rerun on the same retrieved chunks under two prompts:
        original         the Assignment Eight prompt, unchanged. A test-retest
                         control, so a prompt effect is not confused with
                         run-to-run variation.
        single_sentence  identical, except the QUOTE line must be exactly one
                         verbatim sentence of at most 60 words. Enforced in
                         code: a non-compliant answer gets one retry.
     If longer quotes push scores up, single_sentence should score lower than
     original, mostly under fixed 512-word chunks.

Run from the folder that holds pipeline.py and pipeline_results.csv:
    python3 src/followup.py
It asks for the OpenRouter key (input hidden), or reads OPENROUTER_API_KEY.
Standard library only. Every model response is cached in followup_raw.jsonl,
so if the run stops, running it again resumes without paying twice.

Writes:
    followup_texts.json       the rule texts as fetched (for reproducibility)
    followup_wholedoc.csv     experiment A, 12 rows
    followup_sentence.csv     experiment B, 96 rows
    followup_raw.jsonl        every call id and raw model output
    followup_summary.txt      the block to paste back
"""

import os, re, sys, csv, json, time, getpass
import urllib.error, urllib.request
from collections import Counter, defaultdict
from paths import path

try:
    import pipeline as P
except Exception as e:
    sys.exit(f"Could not import pipeline.py ({e}). Run this from the DACSS790T_A7 folder.")

MODEL = "anthropic/claude-haiku-4.5"      # the model behind pipeline_results.csv
MAX_QUOTE_WORDS = 60
CACHE = path("followup_raw.jsonl")
TEXTS = path("followup_texts.json")
CHUNKINGS = ("fixed", "heading")
RETRIEVALS = ("bm25", "tfidf")
CONFIGS = [f"{c}+{r}" for c in CHUNKINGS for r in RETRIEVALS]
CATS = list(P.CATEGORIES)
RUN_DATE = time.strftime("%Y-%m-%d")

QUOTE_LINE_OLD = ("QUOTE: <the exact sentence from the passage you relied on, "
                  "or NONE if the passage does not discuss this category>")
QUOTE_LINE_NEW = ("QUOTE: <exactly ONE complete sentence copied word for word from the "
                  "passage: the single sentence that best supports your score. Do not join "
                  "sentences, do not use ellipses, at most 60 words. Write NONE if the "
                  "passage does not discuss this category>")
if QUOTE_LINE_OLD not in P.PROMPT:
    sys.exit("pipeline.py's prompt has changed; the single-sentence variant cannot be built.")
PROMPT_SENTENCE = P.PROMPT.replace(QUOTE_LINE_OLD, QUOTE_LINE_NEW)

RETRY_MSG = ("Your QUOTE line has {n} sentence(s) and {w} words{e}. Answer again in exactly "
             "the same three-line format, with a QUOTE of exactly one complete sentence of at "
             "most 60 words, copied word for word from the passage, or NONE.")


# ------------------------------------------------------------- model calls

def chat_msgs(key, messages):
    payload = {"model": MODEL, "temperature": P.TEMPERATURE,
               "max_tokens": P.MAX_TOKENS, "messages": messages}
    last = None
    for attempt in range(5):
        try:
            b = P.http_json(f"{P.OR_API}/chat/completions", key, payload)
            return b["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
            if e.code in (400, 401, 403, 404):
                sys.exit(f"Fatal: {last}")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(3 * (attempt + 1))
    sys.exit(f"Gave up after retries: {last}\nRun the script again; finished calls are cached.")


def get_key():
    """Read the key, keep only the sk-or-... token (drops quotes, spaces, 'export X=',
    stray paste characters), show a masked version, and test it before any real call."""
    src = os.environ.get("OPENROUTER_API_KEY", "")
    if not src.strip():
        src = getpass.getpass("Paste your OpenRouter API key (nothing will show) and press Enter: ")
    m = re.search(r"sk-or-[A-Za-z0-9_\-]+", src)
    if not m:
        sys.exit(f"That does not look like an OpenRouter key: they start with sk-or- "
                 f"(received {len(src.strip())} characters). Run again and paste the whole key.")
    key = m.group(0)
    print(f"  using key {key[:9]}...{key[-4:]} ({len(key)} characters)")
    req = urllib.request.Request(f"{P.OR_API}/key",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            info = json.loads(r.read()).get("data", {})
        lim, used = info.get("limit"), info.get("usage")
        print(f"  key accepted by OpenRouter (usage so far ${used}, limit {lim})")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            sys.exit("OpenRouter rejected this key. It may have been deleted or disabled, or "
                     "only part of it was pasted. Create a new key at openrouter.ai "
                     "(Settings > Keys), copy all of it, and run again.")
        print(f"  (key check returned HTTP {e.code}; continuing)")
    except Exception as e:
        print(f"  (key check skipped: {type(e).__name__}; continuing)")
    return key


def load_cache():
    c = {}
    if os.path.exists(CACHE):
        for ln in open(CACHE, encoding="utf-8"):
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                c[r["id"]] = r
    return c


def call(key, cache, cid, messages):
    if cid in cache:
        return cache[cid]["raw"]
    raw = chat_msgs(key, messages)
    rec = {"id": cid, "model": MODEL, "temperature": P.TEMPERATURE,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "raw": raw}
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    cache[cid] = rec
    return raw


# --------------------------------------------------------------- helpers

ABBR = re.compile(r"\b(?:U\.S\.C|U\.S|e\.g|i\.e|etc|Inc|Co|Corp|Nos?|Secs?|Mr|Ms|Dr|Jr|vs?|"
                  r"al|Fed|Reg|approx|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec|[A-Z])\.")


def is_none(q):
    return q.strip().strip('"').strip().upper() in ("", "NONE")


def has_ellipsis(q):
    return "..." in q or "…" in q


def sentence_count(q):
    if is_none(q):
        return 0
    s = q.strip().strip('"').strip()
    s = ABBR.sub(lambda m: m.group(0).replace(".", "<d>"), s)
    s = re.sub(r"\d\.\d", lambda m: m.group(0).replace(".", "<d>"), s)
    s = s.replace("...", " ").replace("…", " ")
    parts = re.split(r"(?<=[.!?])[\"')\]”]*\s+(?=[\"'(\[“]?[A-Z0-9§])", s)
    return len([p for p in parts if p.strip()])


def compliant(q):
    """A single-sentence quote: one sentence, <= 60 words, no ellipsis. NONE complies."""
    if is_none(q):
        return True
    return (sentence_count(q) == 1 and len(q.split()) <= MAX_QUOTE_WORDS
            and not has_ellipsis(q))


def qwords(q):
    return 0 if is_none(q) else len(q.split())


def probe(q):
    """First 12 words of a quote, cut at any ellipsis, normalised."""
    seg = re.split(r"\.\.\.|…", P.normalize(q))[0]
    return " ".join(seg.split()[:12])


def locate(q, text):
    if is_none(q):
        return False
    pr = probe(q)
    return len(pr.split()) >= 5 and pr in P.normalize(text)


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def dist(xs):
    return dict(sorted(Counter(xs).items(),
                       key=lambda kv: (kv[0] is None, kv[0] if kv[0] is not None else 0)))


def anchor_block():
    pilot = json.load(open(path("corpus.json")))
    pu = {u["unit_id"]: u for u in pilot["units"]}
    return "".join(P.ANCHOR_FMT.format(level=lvl, comment=pu[uid]["comment"],
                                       response=pu[uid]["response"], why=P.ANCHOR_WHY[lvl])
                   for lvl, uid in ((2, 5), (1, 10)))


def fetch_text(doc):
    meta = P.fr_meta(doc)
    url = meta.get("full_text_xml_url") or meta.get("raw_text_url")
    if not url:
        sys.exit(f"No full text URL for {doc}.")
    raw = P.http_text(url)
    return P.strip_xml(raw) if url.endswith(".xml") else raw


def load_texts(docs):
    have = json.load(open(TEXTS)) if os.path.exists(TEXTS) else {}
    if all(d in have for d in docs):
        print(f"  rule texts read from {TEXTS}")
        return have
    for d in docs:
        if d not in have:
            print(f"  fetching {d} from the Federal Register")
            have[d] = fetch_text(d)
    json.dump(have, open(TEXTS, "w"), indent=0)
    return have


# ------------------------------------------------------------------- main

def main():
    for f in (path("pipeline_results.csv"), path("corpus.json"), path("corpus_multi.json")):
        if not os.path.exists(f):
            sys.exit(f"Missing {f}. Run this from the DACSS790T_A7 folder.")

    orig = {}
    with open(path("pipeline_results.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            orig[(r["doc"], r["category"], r["config"])] = r
    corpus = json.load(open(path("corpus_multi.json")))
    docs = [r["doc"] for r in corpus]
    label = {r["doc"]: r["label"] for r in corpus}
    ab = anchor_block()

    key = get_key()

    print("Fetching rule texts")
    texts = load_texts(docs)

    # rebuild the Assignment Eight retrieval exactly
    passages = {}
    repro = Counter()
    for d in docs:
        t = texts[d]
        for cn in CHUNKINGS:
            chunks = P.chunk_fixed(t) if cn == "fixed" else P.chunk_headings(t)
            idxs = {"bm25": P.BM25(chunks), "tfidf": P.TFIDF(chunks)}
            for rn in RETRIEVALS:
                cfg = f"{cn}+{rn}"
                for cat, query in P.CATEGORIES.items():
                    sc = idxs[rn].score(query)
                    i = sorted(range(len(chunks)), key=lambda j: -sc[j])[0]
                    passages[(d, cat, cfg)] = (i, len(chunks), chunks[i])
                    o = orig.get((d, cat, cfg))
                    repro["rows"] += 1
                    if o and to_int(o["n_chunks"]) == len(chunks) \
                            and to_int(o["top_chunk_idx"]) == i:
                        repro["match"] += 1
    print(f"  retrieval reproduces Assignment Eight in {repro['match']}/{repro['rows']} cells")
    if repro["match"] < repro["rows"]:
        print("  NOTE: the fetched text differs from November's, so comparisons with")
        print("  Assignment Eight scores are approximate. The original-vs-single-sentence")
        print("  comparison is unaffected (both use this run's chunks).")

    cache = load_cache()
    n_cached = len(cache)
    print(f"\nclassifier {MODEL}, temperature {P.TEMPERATURE}; {n_cached} responses already cached\n")

    # ------------------------------------------------ experiment A
    print("Experiment A: whole-document scoring")
    A = []
    for d in docs:
        t = texts[d]
        for cat in CATS:
            prompt = P.PROMPT.format(anchors=ab, category=cat.replace("_", " "), passage=t)
            raw = call(key, cache, f"A|{d}|{cat}", [{"role": "user", "content": prompt}])
            s, b, q = P.parse_out(raw)
            A.append({"doc": d, "category": cat, "doc_words": len(t.split()),
                      "whole_score": s, "whole_basis": b,
                      "whole_verify": P.verify(s, b, q, t),
                      "quote_found_in_text": locate(q, t),
                      "quote_words": qwords(q), "quote": q[:600],
                      "classifier_model": MODEL, "temperature": P.TEMPERATURE,
                      "run_date": RUN_DATE})
            print(f"  {d} {cat:26s} score={s} basis={b}")
    whole = {(r["doc"], r["category"]): r for r in A}

    # ------------------------------------------------ experiment B
    print("\nExperiment B: original vs single-sentence prompt, same chunks")
    B = []
    for d in docs:
        for cfg in CONFIGS:
            for cat in CATS:
                i, n, passage = passages[(d, cat, cfg)]
                o = orig.get((d, cat, cfg), {})
                for cond in ("original", "single_sentence"):
                    tmpl = P.PROMPT if cond == "original" else PROMPT_SENTENCE
                    prompt = tmpl.format(anchors=ab, category=cat.replace("_", " "),
                                         passage=passage[:14000])
                    msgs = [{"role": "user", "content": prompt}]
                    cid = f"B|{cond}|{d}|{cat}|{cfg}"
                    raw = call(key, cache, cid, msgs)
                    s, b, q = P.parse_out(raw)
                    s1, q1 = s, q
                    first_ok = compliant(q)
                    retried = False
                    if cond == "single_sentence" and not first_ok and s is not None:
                        msg = RETRY_MSG.format(n=sentence_count(q), w=qwords(q),
                                               e=" and an ellipsis" if has_ellipsis(q) else "")
                        raw2 = call(key, cache, cid + "|retry",
                                    msgs + [{"role": "assistant", "content": raw},
                                            {"role": "user", "content": msg}])
                        s, b, q = P.parse_out(raw2)
                        retried = True
                    B.append({"doc": d, "category": cat, "config": cfg,
                              "chunking": cfg.split("+")[0], "retrieval": cfg.split("+")[1],
                              "condition": cond, "top_chunk_idx": i, "n_chunks": n,
                              "passage_words": len(passage.split()),
                              "score": s, "basis": b,
                              "verify_state": P.verify(s, b, q, passage),
                              "quote_words": qwords(q), "quote_sentences": sentence_count(q),
                              "single_sentence_ok": compliant(q),
                              "first_attempt_ok": first_ok, "retried": retried,
                              "first_attempt_score": s1,
                              "first_attempt_quote_words": qwords(q1),
                              "nov23_score": to_int(o.get("model_score")),
                              "quote": q[:600],
                              "classifier_model": MODEL, "temperature": P.TEMPERATURE,
                              "run_date": RUN_DATE})
            print(f"  {d} {cfg:14s} original="
                  f"{[r['score'] for r in B[-12:] if r['condition'] == 'original']}"
                  f"  single="
                  f"{[r['score'] for r in B[-12:] if r['condition'] == 'single_sentence']}")

    for fn, rows in ((path("followup_wholedoc.csv"), A), (path("followup_sentence.csv"), B)):
        with open(fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summarize(A, B, orig, whole, repro, docs, label, len(cache) - n_cached, passages)


# --------------------------------------------------------------- summary

def summarize(A, B, orig, whole, repro, docs, label, new_calls, passages):
    L = []

    def p(s=""):
        print(s)
        L.append(s)

    def nov(d, cat, cfg):
        return to_int(orig.get((d, cat, cfg), {}).get("model_score"))

    p("=" * 72)
    p("PASTE EVERYTHING BELOW THIS LINE BACK INTO THE CHAT")
    p("=" * 72)
    p(f"run_date={RUN_DATE}  classifier={MODEL}  temperature={P.TEMPERATURE}  "
      f"new_calls={new_calls}")
    for d in docs:
        p(f"  {d}  {label[d]}")
    p(f"retrieval reproduces Assignment Eight: {repro['match']}/{repro['rows']} cells")
    p("")

    # ---------------- A
    p("--- A1. whole-document score vs Assignment Eight chunk scores ---")
    p(f"  {'doc':12s}{'category':25s}{'whole':>6s} {'basis':8s}{'found':6s}| "
      + "  ".join(f"{c:13s}" for c in CONFIGS))
    for d in docs:
        for cat in CATS:
            w = whole[(d, cat)]
            p(f"  {d:12s}{cat:25s}{str(w['whole_score']):>6s} {w['whole_basis']:8s}"
              f"{('yes' if w['quote_found_in_text'] else 'no'):6s}| "
              + "  ".join(f"{str(nov(d, cat, c)):13s}" for c in CONFIGS))
    p("")

    p("--- A2. what each zero was (Assignment Eight scores) ---")
    p("  retrieval_miss = whole document scores 1-2 with basis present, chunk scored 0")
    p("  absent         = whole document also finds nothing (basis absent or score 0)")
    tot = Counter()
    for c in CONFIGS:
        z = miss = absent = 0
        for d in docs:
            for cat in CATS:
                if nov(d, cat, c) != 0:
                    continue
                z += 1
                w = whole[(d, cat)]
                if w["whole_basis"] == "present" and (w["whole_score"] or 0) >= 1:
                    miss += 1
                else:
                    absent += 1
        tot.update({"z": z, "miss": miss, "absent": absent})
        p(f"  {c:14s} zeros={z:2d}  retrieval_miss={miss:2d}  absent={absent:2d}")
    p(f"  {'all':14s} zeros={tot['z']:2d}  retrieval_miss={tot['miss']:2d}  "
      f"absent={tot['absent']:2d}")
    incons = [(d, cat, c) for d in docs for cat in CATS for c in CONFIGS
              if (nov(d, cat, c) or 0) >= 1 and whole[(d, cat)]["whole_basis"] == "absent"]
    p(f"  chunk scored 1-2 but whole document judged absent: {len(incons)}")
    for d, cat, c in incons:
        p(f"      {d} {cat} {c} (chunk score {nov(d, cat, c)})")
    p("")

    p("--- A3. did the retrieved chunk contain what the whole-document call quoted? ---")
    found = [(d, cat) for d in docs for cat in CATS if whole[(d, cat)]["quote_found_in_text"]]
    p(f"  cells with a whole-document quote located in the text: {len(found)}/12")
    rows_b0 = {(r["doc"], r["category"], r["config"]): r for r in B
               if r["condition"] == "original"}
    hits_by = {}
    for c in CONFIGS:
        hits = 0
        for d, cat in found:
            hits += int(locate(whole[(d, cat)]["quote"], passages[(d, cat, c)][2]))
        hits_by[c] = hits
        p(f"  {c:14s} chunk contained it in {hits}/{len(found)}")
    p("")

    p("--- A4. mean Assignment Eight score by config ---")
    absent_cells = {(d, cat) for d in docs for cat in CATS
                    if whole[(d, cat)]["whole_basis"] == "absent"
                    or (whole[(d, cat)]["whole_score"] or 0) == 0}
    p(f"  cells the whole-document call judged absent: "
      f"{sorted(f'{d}:{cat}' for d, cat in absent_cells)}")
    for c in CONFIGS:
        allv = [nov(d, cat, c) for d in docs for cat in CATS]
        exv = [nov(d, cat, c) for d in docs for cat in CATS if (d, cat) not in absent_cells]
        p(f"  {c:14s} all={mean(allv):.2f} (n={len(allv)})  "
          f"excluding absent={mean(exv):.2f} (n={len(exv)})")
    p("")

    # ---------------- B
    b0 = [r for r in B if r["condition"] == "original"]
    b1 = [r for r in B if r["condition"] == "single_sentence"]
    k = lambda r: (r["doc"], r["category"], r["config"])
    b1m = {k(r): r for r in b1}

    p("--- B1. test-retest: original prompt today vs Assignment Eight ---")
    same = sum(1 for r in b0 if r["score"] == r["nov23_score"])
    p(f"  identical scores: {same}/{len(b0)}")
    for c in CONFIGS:
        sub = [r for r in b0 if r["config"] == c]
        p(f"  {c:14s} {sum(1 for r in sub if r['score'] == r['nov23_score'])}/{len(sub)}")
    p("")

    p("--- B2. single-sentence compliance ---")
    quoted = [r for r in b1 if r["first_attempt_quote_words"] > 0]
    p(f"  answers with a quote: {len(quoted)}/{len(b1)}")
    p(f"  compliant on first attempt: {sum(r['first_attempt_ok'] for r in quoted)}/{len(quoted)}"
      f"   retried: {sum(r['retried'] for r in b1)}"
      f"   compliant after retry: {sum(r['single_sentence_ok'] for r in quoted)}/{len(quoted)}")
    p(f"  original prompt, quotes with more than one sentence: "
      f"{sum(1 for r in b0 if r['quote_sentences'] > 1)}/"
      f"{sum(1 for r in b0 if r['quote_sentences'] > 0)}")
    p("")

    p("--- B3. mean score by config: Assignment Eight / original today / single sentence ---")
    for c in CONFIGS:
        n8 = mean([r["nov23_score"] for r in b0 if r["config"] == c])
        m0 = mean([r["score"] for r in b0 if r["config"] == c])
        m1 = mean([r["score"] for r in b1 if r["config"] == c])
        p(f"  {c:14s} {n8:.2f} / {m0:.2f} / {m1:.2f}    "
          f"original {dist([r['score'] for r in b0 if r['config'] == c])}  "
          f"single {dist([r['score'] for r in b1 if r['config'] == c])}")
    for name, rows in (("original today", b0), ("single sentence", b1)):
        f_ = mean([r["score"] for r in rows if r["chunking"] == "fixed"])
        h_ = mean([r["score"] for r in rows if r["chunking"] == "heading"])
        p(f"  fixed minus heading, {name:16s}: {f_:.2f} - {h_:.2f} = {f_ - h_:+.2f}")
    p("")

    p("--- B4. cells changed by the single-sentence rule (vs original today) ---")
    ch = [(r, b1m[k(r)]) for r in b0 if r["score"] != b1m[k(r)]["score"]]
    down = sum(1 for a, b in ch if (b["score"] or 0) < (a["score"] or 0))
    p(f"  changed {len(ch)}/{len(b0)}   down {down}   up {len(ch) - down}")
    for c in CHUNKINGS:
        sub = [(a, b) for a, b in ch if a["chunking"] == c]
        p(f"  {c:8s} changed {len(sub)}  down "
          f"{sum(1 for a, b in sub if (b['score'] or 0) < (a['score'] or 0))}")
    for a, b in ch:
        p(f"      {a['doc']} {a['category']:24s} {a['config']:14s} "
          f"{a['score']} -> {b['score']}   quote words {a['quote_words']} -> {b['quote_words']}")
    p("")

    p("--- B5. configuration sensitivity: cells whose score differs across 4 configs ---")
    for name, getter in (("Assignment Eight", lambda d, cat, c: nov(d, cat, c)),
                         ("original today", lambda d, cat, c: rows_b0[(d, cat, c)]["score"]),
                         ("single sentence", lambda d, cat, c: b1m[(d, cat, c)]["score"])):
        moved = sum(1 for d in docs for cat in CATS
                    if len({getter(d, cat, c) for c in CONFIGS}) > 1)
        p(f"  {name:16s} {moved}/12")
    p("")

    p("--- B6. quote length and verification ---")
    for name, rows in (("original today", b0), ("single sentence", b1)):
        for c in CHUNKINGS:
            sub = [r for r in rows if r["chunking"] == c]
            ws = sorted(r["quote_words"] for r in sub if r["quote_words"] > 0)
            med = ws[len(ws) // 2] if ws else 0
            v = Counter(r["verify_state"] for r in sub)
            p(f"  {name:16s} {c:8s} median quote {med:3d} words   verified={v['verified']:2d} "
              f"not_verified={v['not_verified']:2d} not_applicable={v['not_applicable']:2d}")
    multi = [r["score"] for r in b0 if r["quote_sentences"] > 1]
    single = [r["score"] for r in b0 if r["quote_sentences"] == 1]
    p(f"  original prompt: mean score when quote is 1 sentence {mean(single):.2f} (n={len(single)}),"
      f" more than 1 sentence {mean(multi):.2f} (n={len(multi)})")
    p("=" * 72)

    open(path("followup_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\nwrote followup_wholedoc.csv, followup_sentence.csv, followup_raw.jsonl, "
          "followup_summary.txt")


if __name__ == "__main__":
    main()
