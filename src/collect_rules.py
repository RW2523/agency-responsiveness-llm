#!/usr/bin/env python3
"""
DACSS 790T - collect more final rules for the expanded validation set.

Searches the Federal Register for recent final rules from many agencies that
contain a discussion of public comments, keeps short ones (4-30 pages) that
actually discuss commenters, and saves their full text. No parser filter:
rules that answer comments in prose are kept on purpose, because the
Assignment Eight parser only accepted labelled Comment/Response rules.

    python3 src/collect_rules.py

No API key needed. Standard library only. Writes candidate_rules.json.
"""

import json, re, sys, time, urllib.parse
from paths import path

try:
    import pipeline as P
except Exception as e:
    sys.exit(f"Could not import pipeline.py ({e}). Run this from the DACSS790T_A7 folder.")

AGENCIES = [
    "environmental-protection-agency", "agriculture-department", "transportation-department",
    "labor-department", "education-department", "health-and-human-services-department",
    "interior-department", "treasury-department", "commerce-department",
    "securities-and-exchange-commission", "federal-communications-commission",
    "veterans-affairs-department", "housing-and-urban-development-department",
    "justice-department", "small-business-administration",
    "consumer-financial-protection-bureau", "energy-department",
]
TERMS = ['"response to comments"', '"discussion of comments"', '"comments and responses"',
         '"summary of comments"', '"public comments"']
EXCLUDE = {"2026-19207", "2025-12328"}     # already in the study
PER_AGENCY = 2
MIN_PAGES, MAX_PAGES = 4, 30
MIN_COMMENTER_MENTIONS = 8
FIELDS = ["document_number", "citation", "title", "publication_date", "page_length",
          "agencies", "full_text_xml_url", "raw_text_url", "html_url"]


def search(agency, term):
    f = "&".join(f"fields[]={k}" for k in FIELDS)
    url = (f"{P.FR_API}/documents.json?conditions[type][]=RULE"
           f"&conditions[agencies][]={agency}"
           f"&conditions[term]={urllib.parse.quote(term)}"
           f"&conditions[publication_date][gte]=2022-01-01"
           f"&order=relevance&per_page=8&{f}")
    try:
        return P.http_json(url).get("results", []) or []
    except Exception as e:
        print(f"    search failed ({agency}, {term}): {type(e).__name__}")
        return []


def main():
    kept, seen = [], set(EXCLUDE)
    for ag in AGENCIES:
        print(f"{ag}")
        hits = []
        for t in TERMS:
            for h in search(ag, t):
                d = h.get("document_number")
                pages = h.get("page_length") or 0
                if d in seen or not (MIN_PAGES <= pages <= MAX_PAGES):
                    continue
                if not (h.get("full_text_xml_url") or h.get("raw_text_url")):
                    continue
                seen.add(d)
                hits.append(h)
            time.sleep(0.3)
        n = 0
        for h in hits:
            if n >= PER_AGENCY:
                break
            url = h.get("full_text_xml_url") or h.get("raw_text_url")
            try:
                raw = P.http_text(url)
            except Exception as e:
                print(f"    could not download {h['document_number']}: {type(e).__name__}")
                continue
            text = P.strip_xml(raw) if url.endswith(".xml") else raw
            mentions = len(re.findall(r"\bcommenter", text, re.I))
            if mentions < MIN_COMMENTER_MENTIONS:
                print(f"    skip   {h['document_number']}  {h.get('page_length'):>3} pp  "
                      f"{mentions:3d} commenter mentions")
                continue
            kept.append({"doc": h["document_number"], "title": h.get("title"),
                         "agency": P.agency_of(h), "citation": h.get("citation"),
                         "pages": h.get("page_length"), "date": h.get("publication_date"),
                         "html_url": h.get("html_url"), "commenter_mentions": mentions,
                         "words": len(text.split()), "text": text})
            n += 1
            print(f"    KEEP   {h['document_number']}  {h.get('page_length'):>3} pp  "
                  f"{mentions:3d} commenter mentions  {str(h.get('title'))[:60]}")
            time.sleep(0.3)

    json.dump(kept, open(path("candidate_rules.json"), "w"), indent=0)
    print(f"\nsaved {len(kept)} rules from {len({k['agency'] for k in kept})} agencies "
          f"to candidate_rules.json")


if __name__ == "__main__":
    main()
