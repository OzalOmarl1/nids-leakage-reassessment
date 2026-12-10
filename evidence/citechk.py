"""Citation hygiene: cited keys missing from the bib, bib keys never cited, abstract word count.
Run from the workspace root:  python -I evidence/citechk.py"""
import glob, re

bib = open("paper/references.bib", encoding="utf-8").read()
keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
used = set()
CITE = re.compile(r"\\cite[a-z]*\{([^}]*)\}")
for f in glob.glob("sections/*.tex") + glob.glob("paper/tables/*.tex") + glob.glob("paper/figures/*.tex"):
    t = re.sub(r"(?<!\\)%.*", "", open(f, encoding="utf-8").read())
    for m in CITE.findall(t):
        used |= {k.strip() for k in m.split(",") if k.strip()}
for m in CITE.findall(re.sub(r"(?m)^\s*%.*$", "", bib)):   # cites inside bib notes (e.g. companion docs)
    used |= {k.strip() for k in m.split(",") if k.strip()}
print("bib entries:", len(keys), "| cited keys:", len(used))
print("cited but NOT in bib:", sorted(used - keys))
print("in bib but never cited:", sorted(keys - used))
ab = re.sub(r"(?<!\\)%.*", "", open("sections/abstract.tex", encoding="utf-8").read())
print("abstract words:", len(ab.split()))
