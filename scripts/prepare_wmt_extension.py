"""Prepare the P1.8 WMT de-en test sets (newstest2015-2019) for the released WMT14 checkpoint.

Design: docs/superpowers/specs/2026-12-03-wmt-years-design.md.

Each year: the first 200 sentence pairs of the official de-en test set, in file order (as for
WMT14). Task "wmt14" (the checkpoint's task name), split "test". Outputs go to
.local/artifacts/phase1-ext/prepared/wmt<YY>/ (write-once).

Sources: 2015-2018 from the Hugging Face wmt/wmt1X de-en test parquet; 2019 from sacrebleu
(-t wmt19 -l de-en), because wmt/wmt19 has no de-en test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from prepare_phase1_dev import jsonl_bytes, write_once  # noqa: E402

RAW = ROOT / ".local" / "artifacts" / "wmt-ext"
OUTPUT = ROOT / ".local" / "artifacts" / "phase1-ext" / "prepared"
N = 200
YEARS = (2015, 2016, 2017, 2018, 2019)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pairs(year: int) -> tuple[list[tuple[str, str]], dict]:
    if year == 2019:
        src, ref = RAW / "newstest2019-de-en.src", RAW / "newstest2019-de-en.ref"
        de = src.read_text(encoding="utf-8").splitlines()
        en = ref.read_text(encoding="utf-8").splitlines()
        if len(de) != len(en):
            raise ValueError("newstest2019 source and reference line counts differ")
        return list(zip(de, en)), {"origin": "sacrebleu -t wmt19 -l de-en (data.statmt.org)",
                                   "src_sha256": sha256(src), "ref_sha256": sha256(ref),
                                   "total_rows": len(de)}
    import pyarrow.parquet as pq
    path = RAW / f"newstest{year}-de-en.parquet"
    rows = pq.read_table(path).to_pylist()
    pairs = [(r["translation"]["de"], r["translation"]["en"]) for r in rows]
    return pairs, {"origin": f"huggingface wmt/wmt{year % 100} de-en test parquet",
                   "parquet_sha256": sha256(path), "total_rows": len(rows)}


def build(year: int) -> dict:
    pairs, spec = load_pairs(year)
    pairs = pairs[:N]
    if any(not d.strip() or not e.strip() for d, e in pairs):
        raise ValueError(f"newstest{year}: empty source or reference in the first {N}")
    name = f"wmt{year % 100}"
    inputs = [{"task": "wmt14", "split": "test", "input_id": i, "source": d}
              for i, (d, _) in enumerate(pairs)]
    refs = [{"task": "wmt14", "split": "test", "input_id": i, "example_id": f"wmt14:test:{i}",
             "reference_id": f"wmt14:test:{i}", "text": e} for i, (_, e) in enumerate(pairs)]
    d = OUTPUT / name
    h_in = write_once(d / "inputs.jsonl", jsonl_bytes(inputs))
    h_ref = write_once(d / "references.jsonl", jsonl_bytes(refs))
    manifest = {"task": "wmt14", "split": "test", "set": name, "year": year, "count": len(inputs),
                "source": {**spec, "selection": f"first {N} pairs in file order"},
                "input_sha256": h_in, "reference_sha256": h_ref}
    write_once(d / "dataset-manifest.json",
               (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    for year in YEARS:
        m = build(year)
        print(m["set"], m["count"], m["input_sha256"][:16], m["source"]["total_rows"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
