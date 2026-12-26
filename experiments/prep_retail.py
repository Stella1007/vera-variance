"""Convert UCI Online Retail II (Chen 2019; UCI id 502) to parquet."""
import pandas as pd, sys
src, dst = sys.argv[1], sys.argv[2]
sheets = pd.read_excel(src, sheet_name=None, engine="openpyxl")
df = pd.concat(sheets.values(), ignore_index=True)
df.columns = ["Invoice","StockCode","Description","Quantity","InvoiceDate","Price","CustomerID","Country"]
for c in ["Invoice","StockCode","Description","Country"]: df[c] = df[c].astype(str)
df.to_parquet(dst, index=False); print(df.shape, df.InvoiceDate.min(), df.InvoiceDate.max())
