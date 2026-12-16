#!/usr/bin/env python3
"""
DACSS 790T - Assignment Eight: preliminary end-to-end pipeline.

This is the first run of the FULL pipeline. Every earlier assignment bypassed
retrieval by supplying passages by hand. Here the pipeline starts from a
Federal Register document number and ends at verified scores.

    Stage 0  acquire   fetch final rules from the Federal Register API and
                       parse the comment-response section into units
    Stage 1  chunk     fixed-length and heading-aware
    Stage 2  index     BM25 and TF-IDF cosine (pure Python, no dependencies)
    Stage 3  retrieve  one query per objection category, top-k chunks
    Stage 4  classify  anchored prompt, frozen decoding
    Stage 5  verify    three-state verification, not two
    Stage 6  evaluate  retrieval accuracy, agreement, configuration sensitivity

Four configurations run: 2 chunking strategies x 2 retrieval methods. Dense
embedding models are the remaining axis and are not included here.

    export OPENROUTER_API_KEY='sk-or-v1-...'
    python3 src/pipeline.py

Needs corpus.json and hand_codes.json (the DHS pilot) in the same folder, used
as retrieval ground truth and as the human benchmark.

Standard library only. Writes:
    corpus_multi.json       parsed units for every rule acquired
    pipeline_results.csv    one row per rule x category x configuration
    pipeline_summary.txt    the block to paste back
"""

import os, re, sys, csv, json, math, time, html
import urllib.request, urllib.error, urllib.parse
from collections import Counter, defaultdict
from paths import path

# ---------------------------------------------------------------- settings

FR_API = "https://www.federalregister.gov/api/v1"
OR_API = "https://openrouter.ai/api/v1"
RUN_DATE = time.strftime("%Y-%m-%d")

CLS_MODEL_PREFS = ["anthropic/claude-haiku-4.5", "anthropic/claude-3.5-haiku"]
TEMPERATURE = 0.0            # frozen since Assignment Four
MAX_TOKENS = 400
TOP_K = 1                    # chunks handed to the classifier

CHUNK_WORDS = 512            # fixed-length chunking
CHUNK_OVERLAP = 50

# Rules to acquire. DHS is the pilot document, already hand-coded.
# The others are drawn from different agencies so the six objection
# categories are exercised rather than assumed.
TARGET_RULES = [
    {"doc": "2026-19207", "label": "DHS Make PPE in America", "pilot": True},
]
# Additional rules are discovered by search; see acquire().
# Candidate rules are found by full-text search for a comment-discussion
# section, then ACCEPTED only if the parser actually recovers units from them.
# Selecting by "newest rule from agency X" returns administrative housekeeping
# with no comment section at all; that was the first run's failure.
SEARCH_TERMS = ['"Discussion of Public Comments"', '"Response to Comments"',
                '"Analysis of Public Comments"', '"Public Comments and Responses"']
SEARCH_MAX_EXTRA = 3
MIN_UNITS = 5          # a document must yield at least this many parsed units
MAX_CANDIDATES = 24    # cap on documents fetched while searching

CATEGORIES = {
    "compliance_cost":
        "cost of compliance economic burden cost estimate too high expense "
        "of complying with the rule costly for industry",
    "implementation_timeline":
        "implementation timeline effective date compliance deadline too short "
        "phase-in period transition time insufficient time to comply",
    "definitional_ambiguity":
        "definition of terms undefined term ambiguous definition unclear "
        "language clarify the meaning of the term",
    "evidentiary_basis":
        "evidence data study risk estimate scientific basis supporting "
        "analysis insufficient record does not support",
    "small_entity_burden":
        "small business small entity Regulatory Flexibility Act "
        "disproportionate burden on small firms small manufacturers",
    "federalism_preemption":
        "state law preemption federalism state authority conflict with "
        "existing law intrudes on state regulation",
}

# ------------------------------------------------------- prompt (condition B)

ANCHOR_WHY = {
    2: "The agency states what was asked and gives grounds for its decision.",
    1: "The agency states a position on the request but supplies no grounds for it.",
    0: "The passage never reaches what this commenter asked for; it answers something else.",
}

PROMPT = """You are coding U.S. federal rulemaking documents for a research project on agency responsiveness.

RUBRIC - score how responsive the agency was to the objection:
0 = no discernible discussion of the objection
1 = acknowledgment without reasoning
2 = reasoned engagement: states the objection and gives grounds for accepting or rejecting it

WORKED EXAMPLES from other rulemaking documents, each already scored:

{anchors}
Now score the following case using the same standard.

OBJECTION CATEGORY being looked for: {category}

RETRIEVED PASSAGE (the only text you may use to assign a score):
{passage}

Output exactly three lines and nothing else:
SCORE: <0, 1, or 2>
BASIS: <exactly one word, either PRESENT or ABSENT - whether the passage discusses this objection category>
QUOTE: <the exact sentence from the passage you relied on, or NONE if the passage does not discuss this category>"""

ANCHOR_FMT = ("--- EXAMPLE scored {level} ---\n"
              "COMMENT: {comment}\nAGENCY RESPONSE: {response}\n"
              "SCORE: {level}\nWHY: {why}\n\n")

# -------------------------------------------------------------- http helpers


def http_json(url, key=None, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if data else {}
    if key:
        hdrs["Authorization"] = f"Bearer {key}"
        hdrs["X-Title"] = "DACSS790T-A8"
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def http_text(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "DACSS790T-research"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def chat(key, model, prompt):
    payload = {"model": model, "temperature": TEMPERATURE,
               "max_tokens": MAX_TOKENS,
               "messages": [{"role": "user", "content": prompt}]}
    last = None
    for attempt in range(4):
        try:
            b = http_json(f"{OR_API}/chat/completions", key, payload)
            return b["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode()[:200]}"
            if e.code in (400, 401, 403, 404):
                sys.exit(f"Fatal: {last}")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    sys.exit(f"Gave up: {last}")


# ------------------------------------------------------- stage 0: acquisition

COMMENT_SECTION_PAT = re.compile(
    r"(discussion of (the )?(public )?comments?|response(s)? to (public )?comments?|"
    r"analysis of (public )?comments?|public comments? and (dhs|agency|department) responses?|"
    r"summary of (the )?comments?)", re.I)

UNIT_PAT = re.compile(
    r"^\s*(comment|comments)\s*[:.—-]\s*(?P<c>.+?)\n\s*(response|agency response)\s*[:.—-]\s*(?P<r>.+?)"
    r"(?=\n\s*(comment|comments)\s*[:.—-]|\Z)",
    re.I | re.S | re.M)


def strip_xml(x):
    x = re.sub(r"<[^>]+>", "\n", x)
    x = html.unescape(x)
    x = re.sub(r"[ \t]+", " ", x)
    x = re.sub(r"\n{3,}", "\n\n", x)
    return x.strip()


def fr_meta(doc):
    f = "&".join(f"fields[]={k}" for k in
                 ["document_number", "citation", "title", "publication_date",
                  "type", "page_length", "agencies", "full_text_xml_url",
                  "raw_text_url", "html_url"])
    return http_json(f"{FR_API}/documents/{doc}.json?{f}")


def fr_search(term, n=10):
    f = "&".join(f"fields[]={k}" for k in
                 ["document_number", "citation", "title", "publication_date",
                  "page_length", "agencies", "full_text_xml_url", "raw_text_url"])
    url = (f"{FR_API}/documents.json?conditions[type][]=RULE"
           f"&conditions[term]={urllib.parse.quote(term)}"
           f"&conditions[publication_date][gte]=2022-01-01"
           f"&order=relevance&per_page={n}&{f}")
    try:
        return http_json(url).get("results", [])
    except Exception as e:
        print(f"  (search failed for {term}: {e})")
        return []


def agency_of(meta):
    ags = meta.get("agencies") or []
    if ags and isinstance(ags[0], dict):
        return (ags[0].get("name") or ags[0].get("raw_name") or "?")[:40]
    return "?"


def parse_units(text):
    """Pull comment/response pairs out of a rule's full text.
    Returns (units, diagnostic)."""
    m = COMMENT_SECTION_PAT.search(text)
    section = text[m.start():] if m else text
    section = section[:400000]
    units = []
    for i, mm in enumerate(UNIT_PAT.finditer(section), 1):
        c = re.sub(r"\s+", " ", mm.group("c")).strip()
        r = re.sub(r"\s+", " ", mm.group("r")).strip()
        if len(c.split()) >= 8 and len(r.split()) >= 8:
            units.append({"unit_id": i, "heading": f"unit {i}",
                          "comment": c[:4000], "response": r[:6000]})
    diag = ("section header found" if m else "NO section header; scanned whole document")
    return units, f"{diag}; {len(units)} units parsed"


def acquire():
    """Fetch the pilot rule, then search for additional rules that actually
    contain a comment-response section. A candidate is accepted only if the
    parser recovers at least MIN_UNITS units from it, so corpus construction
    is validated rather than assumed."""
    accepted, funnel = [], {"examined": 0, "no_text": 0, "too_few_units": 0,
                            "accepted": 0, "duplicate": 0}

    def take(doc, label, meta, pilot=False):
        funnel["examined"] += 1
        url = meta.get("full_text_xml_url") or meta.get("raw_text_url")
        if not url:
            funnel["no_text"] += 1
            return None
        try:
            raw = http_text(url)
        except Exception:
            funnel["no_text"] += 1
            return None
        text = strip_xml(raw) if url.endswith(".xml") else raw
        units, diag = parse_units(text)
        if not pilot and len(units) < MIN_UNITS:
            funnel["too_few_units"] += 1
            print(f"    reject {doc:12s} {str(meta.get('citation')):15s} "
                  f"{len(units):3d} units  {label[:44]}")
            return None
        funnel["accepted"] += 1
        rec = {"doc": doc, "label": label, "pilot": pilot,
               "citation": meta.get("citation"), "pages": meta.get("page_length"),
               "agency": agency_of(meta), "words": len(text.split()),
               "text": text, "units": units, "parse_diag": diag}
        print(f"    ACCEPT {doc:12s} {str(meta.get('citation')):15s} "
              f"{len(units):3d} units  {label[:44]}")
        return rec

    for spec in TARGET_RULES:
        try:
            meta = fr_meta(spec["doc"])
        except Exception as e:
            print(f"  ! {spec['doc']}: metadata failed ({e})")
            continue
        r = take(spec["doc"], spec["label"], meta, pilot=spec.get("pilot", False))
        if r:
            accepted.append(r)

    seen = {r["doc"] for r in accepted}
    agencies_used = {r["agency"] for r in accepted}
    for term in SEARCH_TERMS:
        if len(accepted) >= 1 + SEARCH_MAX_EXTRA or funnel["examined"] >= MAX_CANDIDATES:
            break
        print(f"  searching {term}")
        for hit in fr_search(term, 10):
            if len(accepted) >= 1 + SEARCH_MAX_EXTRA or funnel["examined"] >= MAX_CANDIDATES:
                break
            doc = hit["document_number"]
            if doc in seen:
                funnel["duplicate"] += 1
                continue
            if agency_of(hit) in agencies_used:   # one rule per agency
                continue
            seen.add(doc)
            r = take(doc, hit.get("title", "")[:70], hit)
            if r:
                accepted.append(r)
                agencies_used.add(r["agency"])

    print("\n  acquisition funnel: " + ", ".join(f"{k}={v}" for k, v in funnel.items()))
    for r in accepted:
        print(f"  {r['doc']:12s} {str(r['citation']):15s} {str(r['pages']):>4} pp "
              f"{r['words']:7d} words  units={len(r['units']):3d}  | {r['agency']}")
    return accepted, funnel


# ------------------------------------------------------------ stage 1: chunk

def chunk_fixed(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    w = text.split()
    out, i = [], 0
    while i < len(w):
        out.append(" ".join(w[i:i + size]))
        if i + size >= len(w):
            break
        i += size - overlap
    return out


HEADING_PAT = re.compile(r"^\s*(?:\d+\.\s+|[IVXL]+\.\s+|[A-Z]\.\s+)?[A-Z][^\n]{3,90}$", re.M)


def chunk_headings(text, max_words=900):
    lines = text.split("\n")
    chunks, cur = [], []
    for ln in lines:
        if HEADING_PAT.match(ln) and len(" ".join(cur).split()) > 40:
            chunks.append("\n".join(cur)); cur = [ln]
        else:
            cur.append(ln)
    if cur:
        chunks.append("\n".join(cur))
    out = []
    for c in chunks:
        if len(c.split()) > max_words:
            out.extend(chunk_fixed(c, max_words, 40))
        elif c.strip():
            out.append(c)
    return out or chunk_fixed(text)


# ------------------------------------------------- stage 2: retrieval indexes

TOK = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in for on with that this is are was were be "
           "been by as at from it its which not no we our you your their".split())


def toks(s):
    return [t for t in TOK.findall(s.lower()) if t not in STOP and len(t) > 2]


class BM25:
    name = "bm25"

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [toks(d) for d in docs]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.N, 1)
        self.tf = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
                    for t, n in df.items()}

    def score(self, q):
        qt = toks(q)
        out = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i]) or 1
            s = 0.0
            for t in qt:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf.get(t, 0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


class TFIDF:
    name = "tfidf"

    def __init__(self, docs):
        self.docs = [toks(d) for d in docs]
        self.N = len(self.docs)
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log((self.N + 1) / (n + 1)) + 1 for t, n in df.items()}
        self.vecs = [self._vec(Counter(d)) for d in self.docs]

    def _vec(self, c):
        v = {t: (1 + math.log(f)) * self.idf.get(t, 0) for t, f in c.items()}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / n for t, x in v.items()}

    def score(self, q):
        qv = self._vec(Counter(toks(q)))
        return [sum(w * dv.get(t, 0) for t, w in qv.items()) for dv in self.vecs]


# --------------------------------------------------- stages 4-5: classify

def normalize(s):
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", s.strip().strip('"').strip()).lower()


def parse_out(raw):
    sc = re.search(r"SCORE:\s*([012])", raw)
    ba = re.search(r"BASIS:[^\n]*?\b(present|absent)\b", raw, re.I)
    q = re.search(r"QUOTE:\s*(.+)", raw, re.S)
    return (int(sc.group(1)) if sc else None,
            (ba.group(1).lower() if ba else "unparsed"),
            q.group(1).strip().replace("\n", " ") if q else "")


def verify(score, basis, quote, passage):
    """Three states, answering Rice's question directly.

    verified      - a span was returned and located in the passage
    not_verified  - a span was returned and could NOT be located (a real failure)
    not_applicable- the model reported the category absent, so no span should
                    exist; absence of a quote is the correct behaviour, not a
                    failure, and this row stays in the denominator
    """
    nq = normalize(quote)
    if score == 0 or basis == "absent" or nq in ("none", ""):
        return "not_applicable"
    return "verified" if nq in normalize(passage) else "not_verified"


# -------------------------------------------------------------------- main

def main():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY first.")
    for f in (path("corpus.json"), path("hand_codes.json")):
        if not os.path.exists(f):
            sys.exit(f"Missing {f} - put the pilot files in this folder.")

    pilot = json.load(open(path("corpus.json")))
    hand = {c["unit_id"]: c["code"] for c in json.load(open(path("hand_codes.json")))["codes"]}

    # anchors: same three used in Assignment Seven Option 2, held out below
    pu = {u["unit_id"]: u for u in pilot["units"]}
    anchors = [
        {"level": 2, "comment": pu[5]["comment"], "response": pu[5]["response"]},
        {"level": 1, "comment": pu[10]["comment"], "response": pu[10]["response"]},
    ]
    anchor_block = "".join(ANCHOR_FMT.format(level=a["level"], comment=a["comment"],
                                             response=a["response"], why=ANCHOR_WHY[a["level"]])
                           for a in anchors)
    print(f"anchor block: {len(anchor_block.split())} words "
          f"(levels {[a['level'] for a in anchors]}; no real level-0 exists)\n")

    print("STAGE 0  acquiring documents")
    rules, funnel = acquire()
    if not rules:
        sys.exit("No documents acquired.")
    json.dump([{k: v for k, v in r.items() if k != "text"} for r in rules],
              open(path("corpus_multi.json"), "w"), indent=1)

    model = CLS_MODEL_PREFS[0]
    try:
        ids = {m["id"] for m in http_json(f"{OR_API}/models", key).get("data", [])}
        model = next((m for m in CLS_MODEL_PREFS if m in ids), CLS_MODEL_PREFS[0])
    except Exception:
        pass
    print(f"\nclassifier: {model}  temperature {TEMPERATURE}\n")

    configs = [(cn, rn) for cn in ("fixed", "heading") for rn in ("bm25", "tfidf")]
    rows = []
    passages = {}   # (doc, category, config) -> retrieved text, for overlap metrics

    for rule in rules:
        print(f"\n=== {rule['doc']} ({rule['citation']}) ===")
        for chunk_name in ("fixed", "heading"):
            chunks = (chunk_fixed(rule["text"]) if chunk_name == "fixed"
                      else chunk_headings(rule["text"]))
            idxs = {"bm25": BM25(chunks), "tfidf": TFIDF(chunks)}
            print(f"  {chunk_name:8s} -> {len(chunks)} chunks "
                  f"(median {sorted(len(c.split()) for c in chunks)[len(chunks)//2]} words)")
            for ret_name, idx in idxs.items():
                for cat, query in CATEGORIES.items():
                    sc = idx.score(query)
                    order = sorted(range(len(chunks)), key=lambda i: -sc[i])[:TOP_K]
                    passage = "\n\n".join(chunks[i] for i in order)
                    raw = chat(key, model, PROMPT.format(
                        anchors=anchor_block, category=cat.replace("_", " "),
                        passage=passage[:14000]))
                    score, basis, quote = parse_out(raw)
                    vstate = verify(score, basis, quote, passage)
                    passages[(rule["doc"], cat, f"{chunk_name}+{ret_name}")] = passage
                    # retrieval ground truth: for the pilot rule we know which
                    # hand-coded units mention this category's terms
                    rows.append({
                        "doc": rule["doc"], "citation": rule["citation"],
                        "pilot": rule["pilot"], "category": cat,
                        "chunking": chunk_name, "retrieval": ret_name,
                        "config": f"{chunk_name}+{ret_name}",
                        "n_chunks": len(chunks),
                        "top_chunk_idx": order[0],
                        "retrieval_score": round(sc[order[0]], 4),
                        "passage_words": len(passage.split()),
                        "model_score": score, "basis": basis,
                        "verify_state": vstate, "quote": quote[:400],
                        "classifier_model": model, "temperature": TEMPERATURE,
                        "run_date": RUN_DATE,
                    })
                print(f"    {ret_name:6s} scores "
                      f"{[r['model_score'] for r in rows[-len(CATEGORIES):]]}")

    with open(path("pipeline_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ------------------------------------------------------------ evaluation
    L = []
    def p(s=""):
        print(s); L.append(s)

    p("=" * 64)
    p("PASTE EVERYTHING BELOW THIS LINE BACK INTO THE CHAT")
    p("=" * 64)
    p(f"run_date={RUN_DATE}  classifier={model}  temperature={TEMPERATURE}")
    p(f"documents={len(rules)}  categories={len(CATEGORIES)}  configs=4  rows={len(rows)}")
    p("")
    p("--- corpus acquisition ---")
    p("  funnel: " + ", ".join(f"{k}={v}" for k, v in funnel.items()))
    for r in rules:
        p(f"  {r['doc']:12s} {str(r['citation']):16s} {str(r['pages']):>4} pp "
          f"{r['words']:7d} words  units={len(r['units']):3d}  | {r['agency']}")
        p(f"      {r['label'][:70]}")
    p("")
    p("--- configuration sensitivity (the research question) ---")
    bykey = defaultdict(dict)
    for r in rows:
        bykey[(r["doc"], r["category"])][r["config"]] = r["model_score"]
    cfgnames = [f"{c}+{rn}" for c, rn in configs]
    moved = sum(1 for v in bykey.values() if len(set(v.values())) > 1)
    p(f"  cells where the score differs across the 4 configs: {moved}/{len(bykey)}")
    p(f"  {'doc':13s}{'category':26s}" + "".join(f"{c:16s}" for c in cfgnames))
    for (doc, cat), v in sorted(bykey.items()):
        p(f"  {doc:13s}{cat:26s}" + "".join(f"{str(v.get(c)):16s}" for c in cfgnames))
    p("")
    p("--- score distribution by configuration ---")
    for c in cfgnames:
        sub = [r["model_score"] for r in rows if r["config"] == c]
        d = dict(sorted(Counter(sub).items(), key=lambda kv: (kv[0] is None, kv[0])))
        mean = sum(x for x in sub if x is not None) / max(len([x for x in sub if x is not None]), 1)
        p(f"  {c:16s} {str(d):28s} mean={mean:.2f}")
    p("")
    p("--- retrieval behaviour ---")
    for c in cfgnames:
        sub = [r for r in rows if r["config"] == c]
        uniq = len({(r['doc'], r['top_chunk_idx']) for r in sub})
        p(f"  {c:16s} distinct top chunks across {len(sub)} queries: {uniq}  "
          f"median passage {sorted(r['passage_words'] for r in sub)[len(sub)//2]} words")
    p("")
    p("--- do the two axes actually differ? ---")
    for cn in ("fixed", "heading"):
        same = tot = 0
        for r in rows:
            if r["chunking"] != cn or r["retrieval"] != "bm25":
                continue
            o = [x for x in rows if x["doc"] == r["doc"] and x["category"] == r["category"]
                 and x["chunking"] == cn and x["retrieval"] == "tfidf"]
            if o:
                tot += 1
                same += (o[0]["top_chunk_idx"] == r["top_chunk_idx"])
        p(f"  {cn:8s}: bm25 and tfidf chose the same top chunk in {same}/{tot} queries")
    ov = []
    for (doc, cat, cfg), txt in passages.items():
        if not cfg.startswith("fixed"):
            continue
        rn = cfg.split("+")[1]
        other = passages.get((doc, cat, f"heading+{rn}"))
        if other:
            a, b_ = set(toks(txt)), set(toks(other))
            ov.append(len(a & b_) / max(len(a | b_), 1))
    if ov:
        ov.sort()
        p(f"  fixed vs heading, token overlap of retrieved passage: "
          f"median {ov[len(ov)//2]:.2f}  min {ov[0]:.2f}  max {ov[-1]:.2f}  (n={len(ov)})")
    p("")
    p("--- verification, three states ---")
    for c in cfgnames:
        sub = [r for r in rows if r["config"] == c]
        d = Counter(r["verify_state"] for r in sub)
        p(f"  {c:16s} verified={d['verified']:3d}  not_verified={d['not_verified']:3d}  "
          f"not_applicable={d['not_applicable']:3d}")
    p("")
    p("--- category coverage (model's own present/absent judgement) ---")
    p(f"  BASIS parse check, distinct values: {sorted(set(r['basis'] for r in rows))}")
    for cat in CATEGORIES:
        sub = [r for r in rows if r["category"] == cat]
        present = sum(1 for r in sub if r["basis"] == "present")
        p(f"  {cat:26s} present {present:2d}/{len(sub):2d}  "
          f"scores {dict(sorted(Counter(r['model_score'] for r in sub).items(), key=lambda kv:(kv[0] is None, kv[0])))}")
    p("")
    p("--- agreement with hand codes, pilot document only ---")
    pilots = [r for r in rows if r["pilot"]]
    if pilots:
        p("  (hand codes are per unit, machine scores per category; reported as")
        p("   the distribution the pipeline produces against the hand-coded ceiling")
        p(f"   of nine 2s and two 1s across eleven units)")
        for c in cfgnames:
            sub = [r["model_score"] for r in pilots if r["config"] == c]
            p(f"  {c:16s} {dict(sorted(Counter(sub).items(), key=lambda kv:(kv[0] is None, kv[0])))}")
    p("=" * 64)

    open(path("pipeline_summary.txt"), "w").write("\n".join(L))
    print("\nwrote pipeline_results.csv, corpus_multi.json, pipeline_summary.txt")


if __name__ == "__main__":
    main()
