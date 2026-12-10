"""Check that every '% ev: <id>' in the given .tex files exists in evidence.json; print id -> value."""
import json, re, sys
E = json.load(open(sys.argv[1], encoding="utf-8"))
idx = {e["id"]: e for e in E["kayitlar"]}
miss = 0
src = 0
for f in sys.argv[2:]:
    t = open(f, encoding="utf-8").read()
    ids = []
    for m in re.findall(r"% ev:([^\n]*)", t):
        for x in re.split(r"[,;]", m):
            x = x.strip().rstrip(".")
            if x and x not in ids and not x.startswith(("def:", "bound:")):  # literals for valchk.py
                ids.append(x)
    print(f"== {f}: {len(ids)} ids")
    for i in ids:
        e = idx.get(i)
        if e is None and re.fullmatch(r"[A-Za-z_]+(\.[^\s.]+)+", i) and "/" not in i and not i.endswith((".py", ".md", ".csv", ".json")):
            top = E  # dotted path into the top-level metadata (e.g. deney_meta.tekrar_sayisi)
            for part in i.split("."):
                top = top.get(part) if isinstance(top, dict) else None
            if top is not None:
                print("META", i, top)
                continue
            miss += 1
            print("MISS", i)
        elif e is None:
            src += 1  # free-text provenance pointer (file:line, STATE decision), not an evidence id
            print("SRC ", i)
        else:
            print("OK  ", i, e.get("deger"))
print("missing:", miss, "| provenance pointers:", src)
