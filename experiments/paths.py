"""Folders used by the experiment scripts. Override with VERA_DATA, VERA_MODELS, VERA_RESULTS or VERA_CACHE."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("VERA_DATA", os.path.join(ROOT, "data"))
MODELS = os.environ.get("VERA_MODELS", os.path.join(ROOT, "models"))
RESULTS = os.environ.get("VERA_RESULTS", os.path.join(ROOT, "results"))
CACHE = os.environ.get("VERA_CACHE", os.path.join(ROOT, "cache"))

PGH_LEDGER = os.path.join(DATA, "pgh", "pgh_gl_2021_2024.parquet")
RETAIL_LEDGER = os.path.join(DATA, "retail", "online_retail_ii.parquet")
