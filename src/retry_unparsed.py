#!/usr/bin/env python3
"""
Re-ask only the calls in compare_raw.jsonl that ended without a readable SCORE
(a model that reasons out loud can run out of room before answering), with a
larger output allowance. Then rebuilds the comparison tables and summary from
the cache, so nothing else is paid for again.

    python3 src/retry_unparsed.py
"""
import builtins, json, sys
import compare_models as C

BIG = 6000

def main():
    items, vprompts, cells = C.build_inputs()
    prompts = {}
    for it in items:
        prompts[("V", it["id"])] = vprompts[it["id"]]
    for c in cells:
        prompts[("C", f"{c['doc']}|{c['category']}|{c['setup']}")] = c["prompt"]
    cache = C.load_cache()
    todo = []
    for cid, r in cache.items():
        if C.parse(r["raw"])[0] is None:
            task, model, rest = cid.split("|", 2)
            todo.append((cid, task, model, rest))
    print(f"{len(todo)} unreadable answers to re-ask")
    if not todo:
        return
    key = C.get_key()
    C.MAX_TOKENS = BIG
    for cid, task, model, rest in todo:
        raw = C.chat(key, model, prompts[(task, rest)])
        rec = {"id": cid, "model": model, "temperature": C.TEMPERATURE, "max_tokens": BIG,
               "retry_of_unparsed": True, "raw": raw}
        with open(C.CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {cid}: score now {C.parse(raw)[0]}")
    print("\nRebuilding tables from the cache (no new calls)...")
    C.get_key = lambda: key
    builtins.input = lambda *a: ""
    C.main()

if __name__ == "__main__":
    main()
