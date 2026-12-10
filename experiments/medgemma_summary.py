"""Counts for the 100 MedGemma-4B reports (heuristic regex counts; read the records to check them).
    python experiments/medgemma_summary.py experiments/results/medgemma_100"""
import sys, json, glob, re
rs = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/*.json"))]
tech = re.compile(r"\b(Tesla|\d(\.\d)?\s*T\b|gadolinium|inversion|SSFP|cine|FLASH|sequence|scanner|slice thickness|TR\b|TE\b)", re.I)
wall = re.compile(r"septal|lateral|anterior|inferior|apical", re.I)
neg = re.compile(r"\bno\b|without|absent|not ", re.I)
n_tech = n_loc = 0
loc = []
for r in rs:
    o = r["output"]
    if tech.search(re.split(r"\n\s*2\)", o)[0]):
        n_tech += 1
    for s in o.split("\n"):
        if re.search("infarct", s, re.I) and wall.search(s) and not neg.search(s):
            n_loc += 1; loc.append(r["patient_id"]); break
print(f"records {len(rs)}; revisions {sorted({r['generation_settings']['revision'] for r in rs})}")
print(f"hit 1024-token limit {sum(r['hit_max_new_tokens'] for r in rs)}; median new tokens {sorted(r['new_tokens'] for r in rs)[len(rs)//2]}")
print(f"technique line with scanner/sequence detail (heuristic regex): {n_tech}")
print(f"names a wall for the infarct: {n_loc} {loc}")
