"""Stale-number check: every decimal number written in the TEXT part of a line carrying '% ev:' ids must equal one of
those ids' current evidence values, rounded to the number of decimals written (sign-insensitive; percentages x100 and
sd/CI forms accepted). Lines whose ids are not numeric are skipped. Exit 2 if any number is unmatched.
Run from the workspace root:  python -I evidence/valchk.py [sections/*.tex]
Limits: matches per source line (a number and its ids must sit on the same line); integers are not checked."""
import glob, json, re, sys

E = {e["id"]: e["deger"] for e in json.load(open("evidence/evidence.json", encoding="utf-8"))["kayitlar"]}
files = sys.argv[1:] or sorted(glob.glob("sections/*.tex"))
NUM = re.compile(r"(?<![\w.])[-\u2212]?\d+\.\d+")
bad = 0
for f in files:
    for ln, line in enumerate(open(f, encoding="utf-8"), 1):
        m = re.search(r"(?<!\\)%\s*ev:(.*)$", line)
        if not m:
            continue
        text = line[: m.start()]
        toks = [x.strip().rstrip(".") for x in re.split(r"[,;]", m.group(1)) if x.strip()]
        # 'def:0.01' (definitional value, e.g. a target rate) / 'bound:0.49' (stated bound over the cited values)
        literal = {t.split(":", 1)[1].strip() for t in toks if t.startswith(("def:", "bound:"))}
        ids = [t for t in toks if not t.startswith(("def:", "bound:"))]
        vals = [E[i] for i in ids if isinstance(E.get(i), (int, float)) and not isinstance(E.get(i), bool)]
        if not vals:
            continue
        cands = set()
        for v in vals:
            for x in (v, abs(v), 100 * v, abs(100 * v)):
                for d in range(0, 6):
                    cands.add((d, round(x, d)))
        # scientific notation a\times10^{e}: compare the mantissa against value / 10^e
        for mant, ex in re.findall(r"(\d+\.\d+)\s*\\times\s*10\^\{?(-?\d+)\}?", text):
            d = len(mant.split(".")[1]); e = int(ex)
            if any(round(abs(v) / 10 ** e, d) == round(float(mant), d) for v in vals):
                literal.add(mant)
        for s in NUM.findall(re.sub(r"\\(ref|label|cite)\{[^}]*\}", "", text)):
            if s.lstrip("-\u2212") in literal:
                continue
            s2 = s.replace("\u2212", "-")
            d = len(s2.split(".")[1]); x = float(s2)
            if (d, round(x, d)) in cands or (d, round(abs(x), d)) in cands:
                continue
            bad += 1
            print(f"{f}:{ln}: '{s}' matches none of {ids[:4]}{'...' if len(ids) > 4 else ''} "
                  f"(values {[round(v, 4) for v in vals[:4]]})")
print(f"unmatched numbers: {bad}")
sys.exit(2 if bad else 0)
