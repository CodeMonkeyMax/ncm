"""Load judge items from frozen candidate runs (offline, read-only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from analyze_phase1 import digest
from metrics import read_jsonl, validate_records

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "configs" / "phase0" / "artifacts.json"
# Source tokens the generating model actually read (`model.prefix_len` in
# .local/artifacts/checkpoints/<task>/config.yaml; sample_candidates.prefix_for keeps
# ids[:prefix_len]). Judges see the same prefix, so a candidate is never judged against
# text its model was not given. WMT14 (96 Qwen tokens) needs no cut: every pilot source
# is at most 92 tokens, and its source is text, not token ids.
MODEL_PREFIX_LEN = {"xsum": 512}


def gpt2_decoder() -> Callable[[list[int]], str]:
    """Return a decoder using the pinned gpt2 tokenizer, loaded offline."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    manifest = json.loads(ARTIFACTS.read_text(encoding="utf-8"))
    spec = {s["task"]: s for s in manifest["development_datasets"]}["xsum"]
    tokenizer_spec = spec["tokenizer"]
    path = snapshot_download(
        tokenizer_spec["repo"], revision=tokenizer_spec["revision"], local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def decode(token_ids: list[int]) -> str:
        return tokenizer.decode(token_ids, skip_special_tokens=True)

    return decode


def _recorded_hash(run_dir: Path) -> str | None:
    for name in ("phase1-analysis.json", "manifest.json"):
        path = run_dir / name
        if not path.exists():
            continue
        value = json.loads(path.read_text(encoding="utf-8")).get("candidate_sha256")
        if isinstance(value, str) and value:
            return value
    return None


def verify_frozen(run_dir: Path) -> None:
    """Raise ValueError unless candidates.jsonl matches a recorded hash."""
    run_dir = Path(run_dir)
    recorded = _recorded_hash(run_dir)
    if recorded is None:
        raise ValueError(f"{run_dir}: no recorded candidate_sha256 to verify against")
    actual = digest(run_dir / "candidates.jsonl")
    if actual != recorded:
        raise ValueError(
            f"{run_dir}: candidates.jsonl hash {actual} differs from recorded {recorded}"
        )


def _dedupe_key(task: str, input_id: int, text: str) -> str:
    payload = json.dumps([task, input_id, text], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_judge_items(
    run_dir: Path,
    input_ids: range | list[int],
    decode: Callable[[list[int]], str],
) -> list[dict[str, Any]]:
    """Build judge items for the given input ids, in input/rank order."""
    run_dir = Path(run_dir)
    wanted = set(input_ids)

    def pick(name: str) -> list[dict[str, Any]]:
        return [row for row in read_jsonl(run_dir / name) if row.get("input_id") in wanted]

    candidates = pick("candidates.jsonl")
    references = pick("references.jsonl")
    contexts = pick("contexts.jsonl")
    present = {row["input_id"] for row in candidates}
    if present != wanted:
        raise ValueError(f"{run_dir}: input ids not found in candidates: {sorted(wanted - present)}")
    task, ordered = validate_records(candidates, references, contexts)

    items = []
    for candidate, reference, context in ordered:
        if task == "xsum":
            source = decode(context["source_token_ids"][:MODEL_PREFIX_LEN["xsum"]])
        else:
            source = context["source_text"]
        text = candidate["text"]
        error = candidate.get("generation_error")
        failed = (isinstance(error, str) and bool(error.strip())) or not text.strip()
        items.append({
            "item_id": candidate["candidate_id"],
            "task": task,
            "input_id": candidate["input_id"],
            "candidate_rank": candidate["candidate_rank"],
            "instructions": context.get("constraints"),
            "source": source,
            "reference": reference["text"],
            "candidate": text,
            "skip_reason": "generation_error" if failed else None,
            "dedupe_key": _dedupe_key(task, candidate["input_id"], text),
        })
    return items
