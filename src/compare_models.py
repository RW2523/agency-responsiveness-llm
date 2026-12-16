#!/usr/bin/env python3
"""
DACSS 790T - model comparison for the final paper (December 2026).

Four classifiers, identical prompts, temperature 0:
    Claude Haiku 4.5 (Anthropic)   - the model behind every earlier result
    GPT-4o (OpenAI)                - the most common model in published text-as-data work
    Gemini Flash (Google)          - a third company
    Qwen (Alibaba, open weights)   - a model anyone can download and run locally

Two tasks, both scored against the human codes in this folder:

  V  Validation set: 40 comment-reply pairs (hand_codes_validation.json)
       30 real pairs from 19 rules (validation_pairs.json)
       10 constructed non-answers (swapped_pairs.json): a real comment with a real
          reply written to a different comment in the same rule
     Prompt: the Assignment Seven Option 2 worked-example prompt (condition B,
     kappa 0.786 for Haiku), with the same three anchors (anchors.json).

  C  The 12 rule x category cells (hand_codes_cells.json), each scored on
       the 4 retrieved passages from Assignment Eight (fixed/heading x BM25/TF-IDF)
       and on the whole document
     Prompt: the Assignment Eight pipeline prompt, unchanged.

Run from the DACSS790T_A7 folder:
    python3 src/compare_models.py
It shows the four models it picked and an estimated cost, then waits for Enter.
To choose models yourself:  python3 src/compare_models.py --models id1,id2,id3,id4
Standard library only. Every response is cached in compare_raw.jsonl, so an
interrupted run resumes without paying twice.

Writes compare_validation.csv, compare_cells.csv, compare_raw.jsonl,
compare_summary.txt (the block to paste back).
"""

import os, re, sys, csv, json, time, getpass, threading
import urllib.request, urllib.error
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from paths import path

try:
    import pipeline as P
    import run_option2 as O
except Exception as e:
    sys.exit(f"Could not import pipeline.py / run_option2.py ({e}). Run this from the DACSS790T_A7 folder.")

API = P.OR_API
TEMPERATURE = 0.0
MAX_TOKENS = 1200          # room for models that reason before answering
CACHE = path("compare_raw.jsonl")
RUN_DATE = time.strftime("%Y-%m-%d")
CONFIGS = [f"{c}+{r}" for c in ("fixed", "heading") for r in ("bm25", "tfidf")]
CATS = list(P.CATEGORIES)
LOCK = threading.Lock()


# ------------------------------------------------------------------ key / http

def get_key():
    src = os.environ.get("OPENROUTER_API_KEY", "")
    if not src.strip():
        src = getpass.getpass("Paste your OpenRouter API key (nothing will show) and press Enter: ")
    m = re.search(r"sk-or-[A-Za-z0-9_\-]+", src)
    if not m:
        sys.exit("That does not look like an OpenRouter key (they start with sk-or-).")
    key = m.group(0)
    print(f"  using key {key[:9]}...{key[-4:]}")
    try:
        req = urllib.request.Request(f"{API}/key", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read()).get("data", {})
        print(f"  key accepted (usage so far ${d.get('usage')}, limit {d.get('limit')})")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            sys.exit("OpenRouter rejected this key. Create a new one and run again.")
    except Exception:
        pass
    return key


class Fatal(Exception):
    pass


def chat(key, model, prompt):
    payload = {"model": model, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
               "messages": [{"role": "user", "content": prompt}]}
    last = None
    for attempt in range(5):
        try:
            b = P.http_json(f"{API}/chat/completions", key, payload, timeout=180)
            msg = b["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if not content and msg.get("reasoning"):
                content = str(msg["reasoning"]).strip()
            if content:
                return content
            last = "empty response"
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:300]
            last = f"HTTP {e.code}: {body}"
            if e.code == 401:
                raise Fatal("OpenRouter rejected the key.")
            if e.code == 402:
                raise Fatal("OpenRouter says the credit limit is reached. Raise it and run again; "
                            "finished calls are cached.")
            if e.code in (400, 404):
                raise Fatal(f"{model}: {last}")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(3 * (attempt + 1))
    return f"[NO ANSWER: {last}]"


def load_cache():
    c = {}
    if os.path.exists(CACHE):
        for ln in open(CACHE, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                c[r["id"]] = r
    return c


def call(key, cache, cid, model, prompt):
    with LOCK:
        if cid in cache:
            return cache[cid]["raw"]
    raw = chat(key, model, prompt)
    rec = {"id": cid, "model": model, "temperature": TEMPERATURE,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "raw": raw}
    with LOCK:
        with open(CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        cache[cid] = rec
    return raw


def parse(raw):
    sc = re.findall(r"SCORE:\s*\**\s*([012])", raw)
    ba = re.findall(r"BASIS:[^\n]*?\b(present|absent)\b", raw, re.I)
    q = re.findall(r"QUOTE:\s*(.+)", raw)
    return (int(sc[-1]) if sc else None,
            ba[-1].lower() if ba else "",
            q[-1].strip() if q else "")


# ------------------------------------------------------------- model picking

def list_models(key):
    try:
        data = P.http_json(f"{API}/models", key).get("data", [])
    except Exception as e:
        sys.exit(f"Could not list OpenRouter models ({e}).")
    return {m["id"]: m for m in data}


def _ver(s):
    return tuple(int(x) for x in re.findall(r"\d+", s)[:2]) or (0,)


def pick_models(M):
    picks = {}
    picks["Haiku 4.5"] = next((m for m in ["anthropic/claude-haiku-4.5"] if m in M), None)
    picks["GPT-4o"] = next((m for m in ["openai/gpt-4o", "openai/gpt-4o-2024-11-20",
                                        "openai/gpt-4o-2024-08-06"] if m in M), None)
    gem = []
    for i in M:
        mm = re.match(r"^google/gemini-(\d+(?:\.\d+)?)-flash(-preview[\w-]*)?$", i)
        if mm and not re.search(r"lite|image|thinking|exp|tts|audio", i):
            gem.append(((_ver(mm.group(1)), 0 if mm.group(2) else 1), i))
    picks["Gemini Flash"] = max(gem)[1] if gem else None
    qw = []
    for i in M:
        if not i.startswith("qwen/") or i.endswith(":free"):
            continue
        if re.search(r"max|plus|turbo|flash|coder|vl|omni|math|thinking|embed|guard|audio|image|qwq|long", i):
            continue
        g = re.search(r"qwen-?(\d+(?:\.\d+)?)", i)
        s = re.search(r"(\d+)b", i)
        if g and s:
            qw.append(((float(g.group(1)), int(s.group(1)), "instruct" in i or "2507" in i), i))
    picks["Qwen (open)"] = max(qw)[1] if qw else None
    return picks


def price(M, mid):
    p = (M.get(mid) or {}).get("pricing") or {}
    try:
        return float(p.get("prompt", 0)) * 1e6, float(p.get("completion", 0)) * 1e6
    except (TypeError, ValueError):
        return 0.0, 0.0


# --------------------------------------------------------------- inputs

def build_inputs():
    need = [path("validation_pairs.json"), path("swapped_pairs.json"), path("hand_codes_validation.json"),
            path("hand_codes_cells.json"), path("anchors.json"), path("corpus.json"), path("followup_texts.json")]
    for f in need:
        if not os.path.exists(f):
            sys.exit(f"Missing {f}. Run this from the DACSS790T_A7 folder.")
    hv = {c["unit_id"]: c["code"] for c in json.load(open(path("hand_codes_validation.json")))["codes"]}
    items = []
    for f, kind in ((path("validation_pairs.json"), "real"), (path("swapped_pairs.json"), "constructed")):
        for o in json.load(open(f)):
            items.append({"id": o["unit_id"], "kind": kind, "doc": o["doc"], "human": hv[o["unit_id"]],
                          "comment": o["comment"], "response": o["response"]})
    anchors = json.load(open(path("anchors.json")))["anchors"]
    vblock = "".join(O.ANCHOR_FMT.format(level=a["level"], comment=a["comment"],
                                         response=a["response"], why=O.WHY[a["level"]])
                     for a in sorted(anchors, key=lambda a: -a["level"]))
    vprompts = {it["id"]: O.PROMPT_B.format(anchors=vblock, comment=it["comment"],
                                            response=it["response"]) for it in items}

    pilot = json.load(open(path("corpus.json")))
    pu = {u["unit_id"]: u for u in pilot["units"]}
    cblock = "".join(P.ANCHOR_FMT.format(level=l, comment=pu[u]["comment"], response=pu[u]["response"],
                                         why=P.ANCHOR_WHY[l]) for l, u in ((2, 5), (1, 10)))
    texts = json.load(open(path("followup_texts.json")))
    hc = {}
    for c in json.load(open(path("hand_codes_cells.json")))["cells"]:
        hc[(c["doc"], c["category"])] = c["code_max"] if c["raised"] else 0
    docs = sorted({d for d, _ in hc})
    cells = []
    for d in docs:
        t = texts[d]
        for cn in ("fixed", "heading"):
            chunks = P.chunk_fixed(t) if cn == "fixed" else P.chunk_headings(t)
            idx = {"bm25": P.BM25(chunks), "tfidf": P.TFIDF(chunks)}
            for rn in ("bm25", "tfidf"):
                for cat, q in P.CATEGORIES.items():
                    sc = idx[rn].score(q)
                    i = sorted(range(len(chunks)), key=lambda j: -sc[j])[0]
                    cells.append({"doc": d, "category": cat, "setup": f"{cn}+{rn}", "passage": chunks[i],
                                  "human": hc[(d, cat)],
                                  "prompt": P.PROMPT.format(anchors=cblock, category=cat.replace("_", " "),
                                                            passage=chunks[i][:14000])})
        for cat in CATS:
            cells.append({"doc": d, "category": cat, "setup": "whole_doc", "passage": t, "human": hc[(d, cat)],
                          "prompt": P.PROMPT.format(anchors=cblock, category=cat.replace("_", " "), passage=t)})
    return items, vprompts, cells


# ------------------------------------------------------------------- stats

def kappa(a, b, cats=(0, 1, 2), weighted=False):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if not n:
        return float("nan")
    k = len(cats)
    w = (lambda i, j: 1 - ((i - j) ** 2) / ((k - 1) ** 2)) if weighted else (lambda i, j: 1.0 if i == j else 0.0)
    po = sum(w(x, y) for x, y in pairs) / n
    pa, pb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(w(i, j) * pa[i] * pb[j] for i in cats for j in cats) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


# -------------------------------------------------------------------- main

def main():
    items, vprompts, cells = build_inputs()
    key = get_key()
    M = list_models(key)
    if "--models" in sys.argv:
        ids = sys.argv[sys.argv.index("--models") + 1].split(",")
        picks = {i: i for i in ids}
    else:
        picks = pick_models(M)
    missing = [k for k, v in picks.items() if not v]
    if missing:
        print(f"  could not find: {missing} (run with --models to choose ids yourself)")
    picks = {k: v for k, v in picks.items() if v}

    words_v = sum(len(p.split()) for p in vprompts.values())
    words_c = sum(len(c["prompt"].split()) for c in cells)
    tok_in = (words_v + words_c) * 1.4
    n_calls = len(items) + len(cells)
    print(f"\n{n_calls} calls per model ({len(items)} validation items, {len(cells)} cell passages)")
    total = 0.0
    for label, mid in picks.items():
        pin, pout = price(M, mid)
        est = tok_in / 1e6 * pin + n_calls * 400 / 1e6 * pout
        total += est
        print(f"  {label:13s} {mid:45s} ${pin:.2f}/M in, ${pout:.2f}/M out   est. ${est:.2f}")
    print(f"  estimated total: ${total:.2f} (upper-end guess; cached calls are free)")
    try:
        input("\nPress Enter to start, or Ctrl-C to stop... ")
    except KeyboardInterrupt:
        sys.exit("\nstopped, nothing spent")

    cache = load_cache()
    before = len(cache)
    failed = {}

    def run_model(label, mid):
        done = 0
        try:
            for it in items:
                call(key, cache, f"V|{mid}|{it['id']}", mid, vprompts[it["id"]])
                done += 1
            for c in cells:
                call(key, cache, f"C|{mid}|{c['doc']}|{c['category']}|{c['setup']}", mid, c["prompt"])
                done += 1
                if done % 25 == 0:
                    print(f"  {label:13s} {done}/{n_calls}")
        except Fatal as e:
            failed[label] = str(e)
            print(f"  {label}: stopped ({e})")
        print(f"  {label:13s} finished {done}/{n_calls}")

    with ThreadPoolExecutor(max_workers=len(picks)) as ex:
        for label, mid in picks.items():
            ex.submit(run_model, label, mid)
    if any("credit limit" in v or "rejected the key" in v for v in failed.values()):
        sys.exit("\n" + "; ".join(failed.values()))

    # ------------------------------------------------------------ tables
    vrows, crows = [], []
    for label, mid in picks.items():
        for it in items:
            r = cache.get(f"V|{mid}|{it['id']}")
            s, _, q = parse(r["raw"]) if r else (None, "", "")
            vrows.append({"model": label, "model_id": mid, "unit_id": it["id"], "kind": it["kind"],
                          "doc": it["doc"], "human": it["human"], "score": s,
                          "quote_verified": bool(q) and P.normalize(q) in P.normalize(it["response"]),
                          "quote": q[:300], "run_date": RUN_DATE})
        for c in cells:
            r = cache.get(f"C|{mid}|{c['doc']}|{c['category']}|{c['setup']}")
            s, b, q = parse(r["raw"]) if r else (None, "", "")
            crows.append({"model": label, "model_id": mid, "doc": c["doc"], "category": c["category"],
                          "setup": c["setup"], "human": c["human"], "score": s, "basis": b,
                          "verify_state": P.verify(s, b, q, c["passage"]), "quote": q[:300],
                          "run_date": RUN_DATE})
    for fn, rows in ((path("compare_validation.csv"), vrows), (path("compare_cells.csv"), crows)):
        with open(fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    summarize(picks, vrows, crows, failed, len(cache) - before)


def summarize(picks, vrows, crows, failed, new_calls):
    L = []

    def p(s=""):
        print(s)
        L.append(s)

    p("=" * 72)
    p("PASTE EVERYTHING BELOW THIS LINE BACK INTO THE CHAT")
    p("=" * 72)
    p(f"run_date={RUN_DATE}  temperature={TEMPERATURE}  new_calls={new_calls}")
    for label, mid in picks.items():
        p(f"  {label:13s} {mid}" + (f"   STOPPED: {failed[label]}" if label in failed else ""))
    p("")

    p("--- V1. validation set (40 items) vs your codes ---")
    p(f"  {'model':13s} {'parsed':>6s} {'exact':>6s} {'kappa':>6s} {'wkappa':>7s} "
      f"{'recall0':>8s} {'recall1':>8s} {'recall2':>8s} {'over':>5s} {'under':>6s}")
    for label in picks:
        R = [r for r in vrows if r["model"] == label]
        ok = [r for r in R if r["score"] is not None]
        h, s = [r["human"] for r in ok], [r["score"] for r in ok]
        rec = {}
        for lv in (0, 1, 2):
            sub = [r for r in ok if r["human"] == lv]
            rec[lv] = f"{sum(r['score'] == lv for r in sub)}/{len(sub)}"
        p(f"  {label:13s} {len(ok):>3d}/{len(R):<2d} {sum(a == b for a, b in zip(h, s)):>3d}/{len(ok):<2d} "
          f"{kappa(h, s):6.3f} {kappa(h, s, weighted=True):7.3f} {rec[0]:>8s} {rec[1]:>8s} {rec[2]:>8s} "
          f"{sum(b > a for a, b in zip(h, s)):5d} {sum(b < a for a, b in zip(h, s)):6d}")
    p("  (over = model scored higher than you; under = lower)")
    p("")

    p("--- V2. confusion matrices (rows = your code, columns = model score 0/1/2) ---")
    for label in picks:
        ok = [r for r in vrows if r["model"] == label and r["score"] is not None]
        p(f"  {label}")
        for lv in (0, 1, 2):
            c = Counter(r["score"] for r in ok if r["human"] == lv)
            p(f"     you={lv}:  {c[0]:3d} {c[1]:3d} {c[2]:3d}")
    p("")

    p("--- V3. the 10 constructed non-answers (correct score is 0) ---")
    for label in picks:
        Z = [r for r in vrows if r["model"] == label and r["kind"] == "constructed"]
        sc = [r["score"] for r in Z]
        p(f"  {label:13s} scored 0: {sum(x == 0 for x in sc)}/10   credited (1 or 2): "
          f"{sum(x in (1, 2) for x in sc)}/10   scores {sc}")
    p("")

    p("--- V4. real pairs only (30) ---")
    for label in picks:
        ok = [r for r in vrows if r["model"] == label and r["kind"] == "real" and r["score"] is not None]
        h, s = [r["human"] for r in ok], [r["score"] for r in ok]
        p(f"  {label:13s} exact {sum(a == b for a, b in zip(h, s))}/{len(ok)}  kappa {kappa(h, s):.3f}  "
          f"model distribution {dict(sorted(Counter(s).items()))}")
    p("")

    p("--- C1. the 12 cells vs your Part A codes (not raised = 0) ---")
    p(f"  {'model':13s} {'setup':14s} {'exact':>6s} {'false_credit':>13s} {'missed':>7s} {'wrong_level':>12s}")
    for label in picks:
        for st in CONFIGS + ["whole_doc"]:
            R = [r for r in crows if r["model"] == label and r["setup"] == st]
            ex = fc = ms = wl = 0
            for r in R:
                h, s = r["human"], r["score"]
                if s == h:
                    ex += 1
                elif s is None:
                    continue
                elif h == 0 and s > 0:
                    fc += 1
                elif h > 0 and s == 0:
                    ms += 1
                else:
                    wl += 1
            p(f"  {label:13s} {st:14s} {ex:>3d}/12 {fc:>13d} {ms:>7d} {wl:>12d}")
    p("")

    p("--- C2. configuration sensitivity: cells whose score differs across the 4 setups ---")
    for label in picks:
        by = defaultdict(set)
        for r in crows:
            if r["model"] == label and r["setup"] in CONFIGS:
                by[(r["doc"], r["category"])].add(r["score"])
        p(f"  {label:13s} {sum(len(v) > 1 for v in by.values())}/12")
    p("")

    p("--- C3. every cell, every model (whole document first, then the 4 setups) ---")
    keys = sorted({(r["doc"], r["category"]) for r in crows})
    for d, cat in keys:
        h = next(r["human"] for r in crows if r["doc"] == d and r["category"] == cat)
        parts = []
        for label in picks:
            g = {r["setup"]: r["score"] for r in crows if r["model"] == label and r["doc"] == d and r["category"] == cat}
            parts.append(f"{label.split()[0][:6]}:{g.get('whole_doc')}|" + "".join(str(g.get(s)) for s in CONFIGS))
        p(f"  {d} {cat:24s} you={h}  " + "  ".join(parts))
    p("=" * 72)
    open(path("compare_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\nwrote compare_validation.csv, compare_cells.csv, compare_raw.jsonl, compare_summary.txt")


if __name__ == "__main__":
    main()
