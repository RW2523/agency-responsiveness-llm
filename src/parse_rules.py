"""Turn the downloaded Federal Register XML (rules_xml.json) into numbered
paragraphs (rules_paras.json), the paragraph numbers used in the hand codes.

Only the SUPPLEMENTARY INFORMATION part onward is kept. <HD> elements become
headings (k="H"); <P> and <FP> become paragraphs (k="P"); footnotes (<FTNT>)
and superscripts (<SU>) are dropped. Paragraphs are numbered from 1 per rule.

Usage:  python3 src/parse_rules.py
"""
import json, re
import xml.etree.ElementTree as ET
from paths import path

SKIP = {"FTNT", "SU"}


def text_of(el):
    parts = []
    def walk(n):
        if n.tag in SKIP:
            if n.tail: parts.append(n.tail)
            return
        if n.text: parts.append(n.text)
        for c in n: walk(c)
        if n.tail and n is not el: parts.append(n.tail)
    walk(el)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def paragraphs(xml):
    root = ET.fromstring(xml)
    start = root.find(".//SUPLINF")
    out = []

    def walk(el):
        if el.tag in SKIP:          # footnotes and everything inside them
            return
        if el.tag in ("HD", "P", "FP"):
            t = text_of(el)
            if t:
                out.append({"k": "H" if el.tag == "HD" else "P", "t": t, "n": len(out) + 1})
            return
        for c in el:
            walk(c)

    walk(start if start is not None else root)
    return out


def main():
    xml = json.load(open(path("rules_xml.json")))
    paras = {doc: paragraphs(x) for doc, x in xml.items()}
    json.dump(paras, open(path("rules_paras.json"), "w"), ensure_ascii=False)
    print(f"saved {sum(len(p) for p in paras.values())} paragraphs from {len(paras)} rules")


if __name__ == "__main__":
    main()
