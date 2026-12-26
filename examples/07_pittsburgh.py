"""The paper's expenditure ledger (City of Pittsburgh). Run `bash experiments/download_data.sh` first."""
import sys

import vera
from vera.ledger.presets import load_pgh, pgh_affinity, pgh_scopes

path = sys.argv[1] if len(sys.argv) > 1 else "data/pgh/pgh_gl_2021_2024.parquet"
df = load_pgh(path)
scopes, affinity = pgh_scopes(df), pgh_affinity(df)
print(len(scopes), "cost-centre scopes (FY2023, FY2024)")

engine = vera.VERA()                       # or llm="llama-cpp:models/qwen1.5b.gguf" as in the paper
for s in scopes[:3]:
    a = engine.analyze(s, affinity=affinity)
    print("\n" + a.to_markdown().split("\n\n| | Posting")[0])
    print(engine.explain(a).text)
