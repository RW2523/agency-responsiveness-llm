#!/usr/bin/env python3
"""
DACSS 790T - download the original Federal Register XML for the collected rules
(and the two study rules), so paragraphs and footnotes stay separate.

    python3 src/fetch_xml.py

No API key needed. Standard library only. Writes rules_xml.json.
"""
import json, sys, time
from paths import path

try:
    import pipeline as P
except Exception as e:
    sys.exit(f"Could not import pipeline.py ({e}). Run this from the DACSS790T_A7 folder.")

docs = ["2026-19207", "2025-12328"] + [r["doc"] for r in json.load(open(path("candidate_rules.json")))]
out = {}
for d in docs:
    try:
        url = P.fr_meta(d).get("full_text_xml_url")
        out[d] = P.http_text(url)
        print(f"  {d}  {len(out[d]):8d} characters")
    except Exception as e:
        print(f"  {d}  FAILED ({type(e).__name__})")
    time.sleep(0.3)
json.dump(out, open(path("rules_xml.json"), "w"))
print(f"\nsaved {len(out)}/{len(docs)} rules to rules_xml.json")
