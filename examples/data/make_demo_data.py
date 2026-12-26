"""Generate the small *synthetic* demo ledgers shipped with the package (src/vera/data/).

They exist to show the API and the CLI without downloading anything. All names are invented. Each ledger contains a
few planted events with known causes, so the output can be checked by eye:

expense ledger (city departments, FY2023-FY2024)
  * Parks / Utilities: Northside Power Co raises its rates by 35 % in 2024
  * Public Works / Maintenance: one exceptional repaving payment to Keystone Paving in 2024
  * Libraries / Supplies: one large Metro Office Supply invoice is paid twice in 2024
  * Public Works / Equipment: two Riverside Fleet Services invoices, normally paid by Parks, are booked to Public Works
  * Libraries / Professional Services: the Archive Consulting engagement ends after 2023

revenue ledger (wholesale sales by region and month, 2023-2024; the plan is last year's same month + 5 %)
  * South, 2024-06: customer Harbor Foods receives a 30 % price concession
  * North, 2024-06: customer Alpine Grocers places no orders
  * North, 2024-06: one exceptional order from Summit Hotels

Run: python examples/data/make_demo_data.py
"""
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "src", "vera", "data")
rng = np.random.default_rng(7)

# ------------------------------------------------------------------------------------- expense ledger
DEPTS = {
    "Parks": {"Utilities": ["Northside Power Co", "City Water Authority"],
              "Maintenance": ["Greenway Landscaping", "Riverside Fleet Services"],
              "Supplies": ["Metro Office Supply", "Field Gear Inc"],
              "Equipment": ["Riverside Fleet Services", "Allied Tools"]},
    "Libraries": {"Utilities": ["Northside Power Co", "City Water Authority"],
                  "Supplies": ["Metro Office Supply", "Bookbinders Co"],
                  "Professional Services": ["Archive Consulting", "Data Systems LLC"],
                  "Maintenance": ["Clean Sweep Services"]},
    "Public Works": {"Utilities": ["Northside Power Co", "Gas & Light Co"],
                     "Maintenance": ["Keystone Paving", "Clean Sweep Services"],
                     "Equipment": ["Allied Tools", "Heavy Machinery Rental"],
                     "Supplies": ["Field Gear Inc", "Metro Office Supply"]},
}
BASE = {"Utilities": 9000, "Maintenance": 6000, "Supplies": 1500, "Equipment": 4000, "Professional Services": 7000}

BASE_V = {(d, a, v): BASE[a] * rng.uniform(0.6, 1.4) for d, accts in DEPTS.items() for a, vs in accts.items() for v in vs}
rows, n = [], 0


def post(dept, acct, v, date, amount, invoice=None, inv_date=None, description="Vendor payment"):
    global n
    n += 1
    rows.append(dict(posting_id=f"GL{n:05d}", posting_date=date, department=dept, gl_account=acct, supplier=v,
                     document_no=f"D{100000 + n}", invoice_no=invoice or f"INV-{v[:3].upper()}-{n:05d}",
                     invoice_date=inv_date or date, description=description, amount=round(amount, 2)))


for year in (2023, 2024):
    for dept, accts in DEPTS.items():
        for acct, vendors in accts.items():
            for v in vendors:
                if v == "Archive Consulting" and year == 2024:
                    continue                                          # engagement ended
                for month in range(1, 13):                            # one payment per month
                    amt = BASE_V[(dept, acct, v)] * rng.lognormal(0, 0.06)
                    if v == "Northside Power Co" and dept == "Parks" and year == 2024:
                        amt *= 1.35                                   # rate increase
                    post(dept, acct, v, pd.Timestamp(year, month, int(rng.integers(1, 28))).date(), amt)
    if year == 2024:
        post("Public Works", "Maintenance", "Keystone Paving", pd.Timestamp("2024-08-14").date(), 118500.00,
             invoice="INV-KEY-RP2024", inv_date=pd.Timestamp("2024-08-10").date(), description="Emergency repaving")
        for month in (4, 9):                                          # fleet services booked to the wrong department
            post("Public Works", "Equipment", "Riverside Fleet Services", pd.Timestamp(2024, month, 12).date(),
                 4400 * rng.lognormal(0, 0.05))
        d = pd.Timestamp("2024-05-06").date()                         # a large supplies order paid twice
        post("Libraries", "Supplies", "Metro Office Supply", d, 26400.00, invoice="INV-MET-77310", inv_date=d)
        post("Libraries", "Supplies", "Metro Office Supply", pd.Timestamp("2024-05-27").date(), 26400.00,
             invoice="INV-MET-77310", inv_date=d)
exp = pd.DataFrame(rows).sort_values(["posting_date", "posting_id"])

# budget: prior-year actual per department and account (+3 %), rounded to hundreds; the 2024 budget of the
# one-off item is the normal run rate, Libraries budgets the large supplies order once and still budgets the
# consulting engagement
act = exp.assign(year=pd.to_datetime(exp.posting_date).dt.year).groupby(["department", "year", "gl_account"]).amount.sum()
bud = []
for (dept, year, acct), a in act.items():
    if year == 2023:
        base = a * rng.uniform(0.98, 1.02)
    else:
        base = act[(dept, 2023, acct)] + (26400 if (dept, acct) == ("Libraries", "Supplies") else 0)  # planned order
    bud.append(dict(department=dept, fiscal_year=year, gl_account=acct, budget=round(base * 1.03, -2)))
budget = pd.DataFrame(bud)

# ------------------------------------------------------------------------------------- revenue ledger
PRODUCTS = {"SKU-101 Olive Oil 1L": 9.5, "SKU-102 Basmati Rice 5kg": 14.0, "SKU-103 Coffee Beans 1kg": 18.0,
            "SKU-104 Green Tea 100ct": 6.5, "SKU-105 Tomato Passata 700g": 2.4, "SKU-106 Dark Chocolate 200g": 3.9}
CUSTOMERS = {"North": ["Alpine Grocers", "Summit Hotels", "Lakeside Market", "Pine Street Deli", "Northgate Cafe"],
             "South": ["Harbor Foods", "Bayview Restaurant", "Coastal Co-op", "Sunrise Bakery", "Marina Bistro"]}
BASKET = {c: list(rng.permutation(list(PRODUCTS))[:3]) for cs in CUSTOMERS.values() for c in cs}
QTY = {(c, p): int(rng.integers(20, 60)) for c in BASKET for p in BASKET[c]}
for c, spend in (("Harbor Foods", 400), ("Alpine Grocers", 400)):   # even spend across the basket
    for p in BASKET[c]:
        QTY[(c, p)] = int(round(spend / PRODUCTS[p]))
lines, m = [], 0
for year in (2023, 2024):
    for month in range(1, 13):
        for region, custs in CUSTOMERS.items():
            for c in custs:
                if c == "Alpine Grocers" and (year, month) == (2024, 6):
                    continue                                          # lost customer this month
                for week in range(3):                                 # three orders a month
                    m += 1
                    inv = f"S{year}{month:02d}-{m:05d}"
                    for p in BASKET[c]:
                        price = PRODUCTS[p] * (1 + 0.02 * (year - 2023))
                        if c == "Harbor Foods" and (year, month) == (2024, 6):
                            price *= 0.70                             # price concession
                        lines.append(dict(line_id=f"L{len(lines) + 1:06d}",
                                          invoice_date=f"{year}-{month:02d}-{1 + 9 * week + int(rng.integers(0, 3)):02d}",
                                          region=region, sku=p, customer=c, invoice_no=inv,
                                          quantity=max(1, int(round(QTY[(c, p)] * rng.lognormal(0, 0.05)))),
                                          unit_price=round(price, 2)))
lines.append(dict(line_id=f"L{len(lines) + 1:06d}", invoice_date="2024-06-18", region="North",
                  sku="SKU-103 Coffee Beans 1kg", customer="Summit Hotels", invoice_no="S202406-EVENT",
                  quantity=900, unit_price=18.36))
rev = pd.DataFrame(lines)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    exp.to_csv(os.path.join(OUT, "demo_expense_postings.csv"), index=False)
    budget.to_csv(os.path.join(OUT, "demo_expense_budget.csv"), index=False)
    rev.to_csv(os.path.join(OUT, "demo_revenue_lines.csv"), index=False)
    print(len(exp), "expense postings,", len(budget), "budget lines,", len(rev), "revenue lines ->", os.path.abspath(OUT))
