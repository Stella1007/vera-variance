"""Download City of Pittsburgh General Ledger (Checkbook Data, Socrata id t8t2-4b5n).
AA = actual ledger postings, B4 = budget ledger.  Fiscal years 2021-2024."""
import json, sys, time, urllib.request, urllib.parse, pandas as pd
BASE = "https://fiscalfocus.pittsburghpa.gov/resource/t8t2-4b5n.json"
out = sys.argv[1]
rows = []
for fy in [2021, 2022, 2023, 2024]:
    for lt in ["AA", "B4"]:
        off = 0
        while True:
            q = {"$where": f"fiscal_year='{fy}' AND ledger_type='{lt}'", "$limit": 50000, "$offset": off, "$order": ":id"}
            url = BASE + "?" + urllib.parse.urlencode(q)
            for attempt in range(3):
                try:
                    data = json.load(urllib.request.urlopen(url, timeout=120)); break
                except Exception as e:
                    print("retry", e); time.sleep(3)
            rows.extend(data); print(fy, lt, off, len(data), flush=True)
            if len(data) < 50000: break
            off += 50000
df = pd.DataFrame(rows)
df.to_parquet(out, index=False)
print(df.shape)
