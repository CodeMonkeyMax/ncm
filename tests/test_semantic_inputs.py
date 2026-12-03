import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from semantic_inputs import MODEL_PREFIX_LEN, ROOT, load_judge_items, verify_frozen


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def build_run(root, task="xsum", texts=None, errors=None, analysis_hash=True, manifest_hash=False):
    texts = texts or {(0, 0): "cand a", (0, 1): "cand b", (1, 0): "cand a", (1, 1): "cand c"}
    errors = errors or {}
    cands, refs, ctxs = [], [], []
    for input_id in (0, 1):
        example_id = f"{task}:test:{input_id}"
        ctx = {"task": task, "input_id": input_id, "example_id": example_id,
               "constraints": "do the task"}
        if task == "xsum":
            ctx["source_token_ids"] = [1, 2, 3]
        else:
            ctx["source_text"] = f"quelle {input_id}"
        ctxs.append(ctx)
        refs.append({"task": task, "split": "test", "input_id": input_id,
                     "example_id": example_id, "reference_id": example_id,
                     "text": ["ref zero", "ref one"][input_id]})
        for rank in (0, 1):
            cands.append({"candidate_id": f"{example_id}:candidate:{rank}", "task": task,
                          "split": "test", "input_id": input_id, "example_id": example_id,
                          "candidate_rank": rank, "text": texts[(input_id, rank)],
                          "generation_error": errors.get((input_id, rank))})
    write_jsonl(root / "candidates.jsonl", cands)
    write_jsonl(root / "references.jsonl", refs)
    write_jsonl(root / "contexts.jsonl", ctxs)
    digest = hashlib.sha256((root / "candidates.jsonl").read_bytes()).hexdigest()
    if analysis_hash:
        (root / "phase1-analysis.json").write_text(
            json.dumps({"candidate_sha256": digest}), encoding="utf-8")
    if manifest_hash:
        (root / "manifest.json").write_text(
            json.dumps({"candidate_sha256": digest}), encoding="utf-8")
    return root


class SemanticInputsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_xsum_items_decode_source_and_join_reference(self):
        run = build_run(self.tmp)
        items = load_judge_items(run, [0], decode=lambda ids: "DECODED " + ",".join(map(str, ids)))
        self.assertEqual(items[0]["source"], "DECODED 1,2,3")
        self.assertEqual(items[0]["reference"], "ref zero")
        self.assertEqual([i["candidate_rank"] for i in items], [0, 1])
        self.assertEqual(items[0]["item_id"], "xsum:test:0:candidate:0")
        self.assertEqual(items[0]["task"], "xsum")
        self.assertEqual(items[0]["input_id"], 0)
        self.assertEqual(items[0]["instructions"], "do the task")
        self.assertEqual(items[0]["candidate"], "cand a")
        self.assertIsNone(items[0]["skip_reason"])

    def test_xsum_source_is_cut_to_what_the_model_read(self):
        # The XSum model reads only the first MODEL_PREFIX_LEN["xsum"] source tokens, so
        # the judges must see the same prefix, not the full stored article.
        run = build_run(self.tmp)
        long_ids = list(range(1000, 1000 + MODEL_PREFIX_LEN["xsum"] + 40)) + [50257] * 8
        ctxs = [json.loads(l) for l in (run / "contexts.jsonl").read_text().splitlines()]
        ctxs[0]["source_token_ids"] = long_ids
        write_jsonl(run / "contexts.jsonl", ctxs)
        seen = []
        load_judge_items(run, [0], decode=lambda ids: seen.append(list(ids)) or "x")
        self.assertEqual(seen[0], long_ids[:MODEL_PREFIX_LEN["xsum"]])

    def test_xsum_prefix_len_matches_checkpoint_config(self):
        config = ROOT / ".local" / "artifacts" / "checkpoints" / "xsum" / "config.yaml"
        if not config.exists():
            self.skipTest("xsum checkpoint config not available")
        match = re.search(r"^\s*prefix_len:\s*(\d+)", config.read_text(encoding="utf-8"), re.M)
        self.assertEqual(int(match.group(1)), MODEL_PREFIX_LEN["xsum"])

    def test_wmt14_source_is_source_text(self):
        run = build_run(self.tmp, task="wmt14")
        items = load_judge_items(run, range(2), decode=str)
        self.assertEqual(items[0]["source"], "quelle 0")
        self.assertEqual(items[2]["source"], "quelle 1")

    def test_generation_error_is_kept_and_marked(self):
        run = build_run(self.tmp, texts={(0, 0): "x", (0, 1): "", (1, 0): "y", (1, 1): "z"},
                        errors={(0, 1): "boom"})
        items = load_judge_items(run, [0], decode=str)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1]["skip_reason"], "generation_error")
        self.assertIsNone(items[0]["skip_reason"])

    def test_identical_texts_share_dedupe_key_only_within_input(self):
        run = build_run(self.tmp)
        items = load_judge_items(run, [0, 1], decode=str)
        by_id = {i["item_id"]: i["dedupe_key"] for i in items}
        a0 = by_id["xsum:test:0:candidate:0"]
        a1 = by_id["xsum:test:1:candidate:0"]
        self.assertNotEqual(a0, a1)
        self.assertNotEqual(a0, by_id["xsum:test:0:candidate:1"])
        second_run = self.tmp / "b"
        second_run.mkdir()
        run2 = build_run(second_run,
                         texts={(0, 0): "same", (0, 1): "same", (1, 0): "same", (1, 1): "q"})
        items2 = load_judge_items(run2, [0, 1], decode=str)
        keys = [i["dedupe_key"] for i in items2]
        self.assertEqual(keys[0], keys[1])     # same text, same input
        self.assertNotEqual(keys[0], keys[2])  # same text, other input
        self.assertEqual(len(keys[0]), 64)

    def test_input_id_filter_excludes_other_inputs(self):
        run = build_run(self.tmp)
        items = load_judge_items(run, [1], decode=str)
        self.assertEqual({i["input_id"] for i in items}, {1})
        self.assertEqual(len(items), 2)

    def test_missing_input_id_raises(self):
        run = build_run(self.tmp)
        with self.assertRaises(ValueError):
            load_judge_items(run, [0, 7], decode=str)

    def test_verify_frozen_accepts_matching_hash(self):
        verify_frozen(build_run(self.tmp))

    def test_verify_frozen_uses_manifest_hash_when_no_analysis(self):
        verify_frozen(build_run(self.tmp, analysis_hash=False, manifest_hash=True))

    def test_verify_frozen_rejects_changed_candidates(self):
        run = build_run(self.tmp)
        path = run / "candidates.jsonl"
        path.write_text(path.read_text(encoding="utf-8") + "tampered", encoding="utf-8")
        with self.assertRaises(ValueError):
            verify_frozen(run)

    def test_verify_frozen_rejects_run_without_recorded_hash(self):
        run = build_run(self.tmp, analysis_hash=False)
        with self.assertRaises(ValueError):
            verify_frozen(run)


if __name__ == "__main__":
    unittest.main()
