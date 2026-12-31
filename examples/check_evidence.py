"""Verify the released numeric evidence without model weights or a GPU."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "paper_evidence"
with (root / "PUBLIC_SHA256_MANIFEST.csv").open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    data = (root / row["path"]).read_bytes()
    assert len(data) == int(row["bytes"]), row["path"]
    assert hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]
print(f"Verified {len(rows)} evidence files.")
