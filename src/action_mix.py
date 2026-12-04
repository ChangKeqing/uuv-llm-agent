"""Actions and losses by cause per deployment (main 4 families, rep 0) -> results/action_mix.json."""
import json, os, re, collections
ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
FILES = ["main_opt_v3.jsonl", "main_claude.jsonl", "main_hyb_v3.jsonl"]
cnt = collections.defaultdict(lambda: collections.Counter()); n = collections.Counter()
for f in FILES:
    for l in open(os.path.join(R, f)):
        r = json.loads(l); s = r["summary"]
        if s["family"] == "field" or s["rep"] != 0 or (f == "main_claude.jsonl" and s["policy"] == "claude:hyb"):
            continue
        p = s["policy"]; n[p] += 1
        for d in r["days"]:
            for a in d["plan"].values():
                cnt[a][p] += 1
            for e in d["events"]:
                m = re.match(r"LOSS \S+ (\w+)", e)
                if m:
                    cnt["LOSS_" + m.group(1)][p] += 1
                if e.startswith("instr_viol hold"):
                    cnt["IV_hold"][p] += 1
                if e.startswith("instr_viol swapban"):
                    cnt["IV_swapban"][p] += 1
out = {k: {p: round(v[p] / n[p], 2) for p in sorted(n)} for k, v in cnt.items()}
json.dump(out, open(os.path.join(R, "action_mix.json"), "w"), indent=1)
print(json.dumps(out))
