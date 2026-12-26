"""Export VarBench task manifests (one row per task) for release: split, seed, scope, driver type, entity,
magnitude and the gold postings with their variance deltas."""
import sys, json, pickle, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from experiments.paths import DATA, RESULTS, CACHE  # noqa: F401
splits = [("dev", f"{RESULTS}/tasks_main.pkl", 0), ("test", f"{RESULTS}/tasks_test.pkl", 1),
          ("disjoint", f"{RESULTS}/tasks_disjoint.pkl", 2)]
rows = []
for name, path, seed in splits:
    for t in pickle.load(open(path, "rb")):
        g = t["gold"]
        rows.append(dict(split=name, seed=seed, task_id=t["task_id"], dataset=t["task_id"].split("-")[0], base_scope=t["base"],
                         driver_type=g["type"], entities="|".join(sorted(map(str, g["entities"]))), magnitude_m=g.get("m"),
                         evidence_period=g.get("period"), n_gold_postings=len(g["txns"]),
                         gold_postings=json.dumps(list(map(str, g["txns"]))),
                         gold_deltas=json.dumps([round(float(x), 2) for x in g["deltas"]])))
df = pd.DataFrame(rows)
df.to_csv(f"{RESULTS}/varbench_manifest.csv", index=False)
print(df.groupby(["split", "dataset"]).size())
