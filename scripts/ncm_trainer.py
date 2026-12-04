"""Minimal NCM generator trainer on the pinned upstream model code (training plan T-1/T0/T1).

Design: docs/superpowers/specs/2026-12-03-training-plan-design.md.

The upstream release has no training code. This module builds the teacher-forced
generator input exactly as upstream `NextConceptTransformer.generate()` builds it
level by level, so that one masked forward pass gives every level's logits:

  x = [ encoder.wte(puzzle tokens)[:, :P]      raw-token prefix (raw_token_prefix: true)
        l0_queries                              level-0 query slots (query_level0: true)
        vq.idx_to_ncm_input(codes) ]            levels 1..n-1: area-downsampled running z_hat

With attn_pattern block_diagonal and per-level RoPE positions, forward() on this input equals
generate() on the same codes. `parity` checks this on the released Sudoku-hard model.

Subcommands:
  parity   T-1 gate: generate() greedy codes == argmax of teacher-forced forward() on those codes
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".local" / "upstream" / "ncm"
CHECKPOINTS = ROOT / ".local" / "artifacts" / "checkpoints"
DATASETS = ROOT / ".local" / "artifacts" / "datasets"
sys.path.insert(0, str(UPSTREAM))


def load_released(task_path: str, device: str):
    """Tokenizer + generator for a released checkpoint dir, e.g. 'sudoku/hard'."""
    import torch
    from omegaconf import OmegaConf
    from models.next_concept import NextConceptTransformer
    from tokenization.vqvae_tokenizer import VQVAETokenizer

    ck = CHECKPOINTS / task_path
    cfg = OmegaConf.load(ck / "config.yaml")
    cfg.tokenizer.vqvae.checkpoint_path = str(ck / cfg.checkpoints.tokenizer)
    tk = VQVAETokenizer.from_config(cfg.tokenizer)
    tk.vqvae = tk.vqvae.to(device).eval()
    net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).to(device)
    # Pinned project artifact (hash-checked by the Phase 0 adapter), not untrusted input.
    sd = torch.load(ck / cfg.checkpoints.generator, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model"], strict=True)
    net.eval()
    return cfg, tk, net


def build_inputs(net, tk, prefix_tokens, codes):
    """Teacher-forced generator input [B, P + L, embed_dim] for target codes [B, L]."""
    import torch
    P = net.prefix_len
    enc = tk.vqvae.encoder
    assert getattr(net.config, "raw_token_prefix", False), "only raw_token_prefix models are supported"
    assert net.query_level0 and not net.l0_ar and not net.use_ctx_encoder and not net.use_post_upsample_conv
    z_prefix = enc.wte(prefix_tokens)[:, :P, :]
    q0 = net.build_l0_query_input(prefix_tokens.shape[0], z_prefix.dtype)
    rest = tk.vqvae.vq.idx_to_ncm_input(codes).to(z_prefix.dtype)
    return torch.cat([z_prefix, q0, rest], dim=1)


def released_sudoku(level: str):
    # Pinned release artifacts (hashes in configs/phase0/artifacts.json).
    d = DATASETS / "sudoku" / level
    puzzles = pickle.load(open(d / "puzzles.pickle", "rb"))
    solutions = pickle.load(open(d / "solutions.pickle", "rb"))
    return puzzles, solutions


def cmd_parity(args) -> int:
    import torch
    torch.manual_seed(0)
    dev = args.device
    cfg, tk, net = load_released("sudoku/hard", dev)
    puzzles, solutions = released_sudoku("hard")
    n, bs = args.n, args.batch_size
    P, L = net.prefix_len, net.L
    stats = {"n": n, "device": dev, "generate_vs_forward_code_mismatch": 0,
             "generate_vs_forward_puzzles_mismatched": 0, "max_abs_logit_diff_level0": 0.0,
             "teacher_forced_code_acc": 0.0, "teacher_forced_level_acc": [0.0] * len(net.levels),
             "tokenizer_roundtrip_exact": 0, "greedy_exact_solutions": 0}
    lv = net.levels
    started = time.time()
    with torch.no_grad():
        for s in range(0, n, bs):
            idx = list(range(s, min(n, s + bs)))
            B = len(idx)
            prefix = torch.tensor([list(puzzles[i])[:P] for i in idx], device=dev)
            sol = torch.tensor([list(solutions[i]) for i in idx], device=dev)
            # 1) upstream greedy generation
            g = net.generate(None, prefix, temperature=0.0, top_k=0, top_p=1.0)
            # 2) teacher-forced forward on the generated codes
            logits = net(build_inputs(net, tk, prefix, g))
            pred = logits.argmax(-1)
            mism = (pred != g)
            stats["generate_vs_forward_code_mismatch"] += int(mism.sum())
            stats["generate_vs_forward_puzzles_mismatched"] += int(mism.any(1).sum())
            # level-0 logits: forward vs generate's own level-0 pass
            P0 = lv[0]
            q = net.transformer.wte(net.build_l0_query_input(B))
            q = q + net.transformer.wle(net.lvl_1L[:, :P0])
            h = torch.cat([net.transformer.wte(tk.vqvae.encoder.wte(prefix)[:, :P, :]), q], dim=1)
            m0 = torch.zeros(1, 1, P + P0, P + P0, device=dev)
            m0[:, :, :P, P:] = float("-inf")
            for block in net.transformer.blocks:
                h = block(h, attn_mask=m0, rope_cos_sin=(net.rope_cos_gen_0, net.rope_sin_gen_0))
            l0_gen = net.lm_heads[0](net.transformer.ln_f(h)[:, P:, :])
            d = (l0_gen - logits[:, :P0, :l0_gen.shape[-1]]).abs().max().item()
            stats["max_abs_logit_diff_level0"] = max(stats["max_abs_logit_diff_level0"], d)
            # 3) teacher forcing on the true solution codes
            true_codes = tk.vqvae.encode(sol)
            rt = tk.vqvae.decode(true_codes).argmax(-1)
            stats["tokenizer_roundtrip_exact"] += int((rt == sol).all(1).sum())
            tf = net(build_inputs(net, tk, prefix, true_codes)).argmax(-1)
            stats["teacher_forced_code_acc"] += float((tf == true_codes).float().mean(1).sum())
            off = 0
            for k, l in enumerate(lv):
                stats["teacher_forced_level_acc"][k] += float(
                    (tf[:, off:off + l] == true_codes[:, off:off + l]).float().mean(1).sum())
                off += l
            # 4) greedy grid correctness, via the upstream decode path
            _, zl = tk.vqvae.vq.idx_to_zhats(g, return_zlevels=True)
            grid = tk.vqvae.decoder(zl[-1]).argmax(-1)
            stats["greedy_exact_solutions"] += int((grid == sol).all(1).sum())
            print(f"  {s + B}/{n} mismatched codes so far {stats['generate_vs_forward_code_mismatch']}", flush=True)
    stats["teacher_forced_code_acc"] /= n
    stats["teacher_forced_level_acc"] = [round(a / n, 4) for a in stats["teacher_forced_level_acc"]]
    stats["seconds"] = round(time.time() - started, 1)
    stats["gate_pass"] = (stats["generate_vs_forward_code_mismatch"] == 0
                          and stats["max_abs_logit_diff_level0"] < 1e-3)
    out = ROOT / "runs" / "t-1-parity-v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"parity-{dev}.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0 if stats["gate_pass"] else 1


# ---- training ----------------------------------------------------------------------------

POWER_LIMIT_W = 260.0      # owner decision 7: stop if draw stays above this
POWER_WINDOW_S = 10.0
STOP_EXIT = {"stop_file": 0, "max_minutes": 0, "done": 0, "power": 5, "nonfinite": 6}


def grid_tokens(digits: str, puzzle: bool) -> list[int]:
    """81 digits -> release format. Puzzle: 11, rows joined by 10, 11 (91). Solution: rows joined by 10 (89)."""
    out = [11] if puzzle else []
    for r in range(9):
        if r:
            out.append(10)
        out += [int(c) for c in digits[9 * r:9 * r + 9]]
    return out + ([11] if puzzle else [])


def load_split(path: Path):
    import torch
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    prefix = torch.tensor([grid_tokens(r["puzzle"], True) for r in rows], dtype=torch.long)
    sol = torch.tensor([grid_tokens(r["solution"], False) for r in rows], dtype=torch.long)
    return prefix, sol


def load_grids(path: Path):
    """Raw 9x9 digit grids (0 = blank in puzzles), for on-the-fly augmentation."""
    import torch
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    puz = torch.tensor([[int(c) for c in r["puzzle"]] for r in rows], dtype=torch.long).view(-1, 9, 9)
    sol = torch.tensor([[int(c) for c in r["solution"]] for r in rows], dtype=torch.long).view(-1, 9, 9)
    return puz, sol


def grids_to_tokens(grids, puzzle: bool):
    """Batched grid_tokens: [B, 9, 9] -> [B, 91] (puzzle) or [B, 89] (solution)."""
    import torch
    B = grids.shape[0]
    sep = torch.full((B, 9, 1), 10, dtype=grids.dtype, device=grids.device)
    flat = torch.cat([grids, sep], dim=2).reshape(B, 90)[:, :89]
    if not puzzle:
        return flat
    edge = torch.full((B, 1), 11, dtype=grids.dtype, device=grids.device)
    return torch.cat([edge, flat, edge], dim=1)


def _line_perm(B: int, device, gen=None):
    """Per-sample validity-preserving permutation of 9 lines: bands, then lines within each band."""
    import torch
    band = torch.rand(B, 3, device=device, generator=gen).argsort(1)
    within = torch.rand(B, 3, 3, device=device, generator=gen).argsort(2)
    return (band[:, :, None] * 3 + within).reshape(B, 9)


def augment_grids(puz, sol, gen=None):
    """Same random Sudoku symmetry for each puzzle and its solution: digit relabel (blank 0 fixed),
    row and column permutations within bands/stacks, band/stack permutations, and transpose (p=0.5)."""
    import torch
    B, dev = puz.shape[0], puz.device
    digit = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev),
                       torch.rand(B, 9, device=dev, generator=gen).argsort(1) + 1], dim=1)  # [B, 10]
    puz = digit.gather(1, puz.reshape(B, 81)).view(B, 9, 9)
    sol = digit.gather(1, sol.reshape(B, 81)).view(B, 9, 9)
    r = _line_perm(B, dev, gen)[:, :, None].expand(B, 9, 9)
    puz, sol = puz.gather(1, r), sol.gather(1, r)
    c = _line_perm(B, dev, gen)[:, None, :].expand(B, 9, 9)
    puz, sol = puz.gather(2, c), sol.gather(2, c)
    t = (torch.rand(B, device=dev, generator=gen) < 0.5)[:, None, None]
    return torch.where(t, puz.transpose(1, 2), puz), torch.where(t, sol.transpose(1, 2), sol)


class PowerWatch:
    """Polls nvidia-smi every 0.5 s; tripped if draw stays above the limit for the window."""

    def __init__(self, limit_w=POWER_LIMIT_W, window_s=POWER_WINDOW_S, log_path=None):
        import threading
        self.limit, self.window, self.log_path = limit_w, window_s, log_path
        self.tripped, self.peak, self._above_since = False, 0.0, None
        self.read_failures, self.max_read_failures = 0, 20  # about 10 s of failed nvidia-smi reads
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()
        return self

    def close(self):
        self._stop.set()

    def _run(self):
        import subprocess
        log = open(self.log_path, "a", encoding="utf-8") if self.log_path else None
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()[0]
                w, util, mem = (float(x) for x in out.split(","))
            except Exception:
                # Fail closed: without power readings the UPS guard is blind, so stop the job.
                self.read_failures += 1
                if self.read_failures >= self.max_read_failures:
                    self.tripped = True
                self._stop.wait(0.5)
                continue
            self.read_failures = 0
            now = time.time()
            self.peak = max(self.peak, w)
            if log:
                log.write(f"{now:.1f},{w},{util},{mem}\n")
                log.flush()
            if w > self.limit:
                self._above_since = self._above_since or now
                if now - self._above_since >= self.window:
                    self.tripped = True
            else:
                self._above_since = None
            self._stop.wait(0.5)


def corruption_rates(n_levels: int, hi: float, lo: float) -> list[float]:
    """Per-level input corruption rate, linear from hi (coarsest) to lo (finest)."""
    if n_levels == 1:
        return [hi]
    return [hi + (lo - hi) * k / (n_levels - 1) for k in range(n_levels)]


def lr_at(step, total, peak, floor, warmup):
    import math
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t))


def _save(path: Path, state: dict):
    import torch
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def greedy_exact(net, tk, prefix, sol, batch_size=250) -> tuple[int, int]:
    """Greedy (temperature 0) solves via upstream generate() and decode; returns (exact, n)."""
    import torch
    was_training = net.training
    net.eval()
    exact = 0
    with torch.no_grad():
        for s in range(0, len(prefix), batch_size):
            p = prefix[s:s + batch_size].to(next(net.parameters()).device)
            g = net.generate(None, p, temperature=0.0, top_k=0, top_p=1.0)
            _, zl = tk.vqvae.vq.idx_to_zhats(g, return_zlevels=True)
            grid = tk.vqvae.decoder(zl[-1]).argmax(-1)
            exact += int((grid.cpu() == sol[s:s + batch_size]).all(1).sum())
    net.train(was_training)
    return exact, len(prefix)


def cmd_train(args) -> int:
    import random
    import numpy as np
    import torch
    import torch.nn.functional as F
    from models.next_concept import NextConceptTransformer

    out = ROOT / "runs" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "last.pt"
    dev = "cuda"
    cfg, tk, released = load_released("sudoku/hard", dev)
    for prm in tk.vqvae.parameters():
        prm.requires_grad_(False)
    data_dir = ROOT / ".local" / "artifacts" / "sudoku-train" / args.data
    tr_prefix, tr_sol = load_split(data_dir / "train.jsonl")
    dv_prefix, dv_sol = load_split(data_dir / "dev.jsonl")
    if args.train_limit:
        tr_prefix, tr_sol = tr_prefix[:args.train_limit], tr_sol[:args.train_limit]
    if args.augment:  # targets change every draw: keep raw grids on GPU, encode per micro-batch
        tr_puz, tr_sol9 = (g.to(dev) for g in load_grids(data_dir / "train.jsonl"))
        if args.train_limit:
            tr_puz, tr_sol9 = tr_puz[:args.train_limit], tr_sol9[:args.train_limit]
        tr_codes = None
    else:
        with torch.no_grad():  # frozen tokenizer: encode targets once
            tr_codes = torch.cat([tk.vqvae.encode(tr_sol[s:s + 2048].to(dev)).cpu()
                                  for s in range(0, len(tr_sol), 2048)])
    N = len(tr_prefix)
    spec = {k: v for k, v in vars(args).items() if k not in ("func", "milestones_set")}
    spec.update(train_size=N, dev_size=len(dv_prefix), power_limit_w=POWER_LIMIT_W,
                data_manifest=json.loads((data_dir / "manifest.json").read_text(encoding="utf-8")))
    spec_path = out / "train-spec.json"
    if not spec_path.exists():
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    torch.manual_seed(args.seed)
    if args.init == "released":
        net = released
    else:
        net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).to(dev)
        del released
    torch.cuda.empty_cache()  # drop the one-off target-encode workspace before training
    net.train()
    decay = [p for n, p in net.named_parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for n, p in net.named_parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.99), fused=True)
    step, epoch, pos = 0, 0, 0
    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # our own checkpoint
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, epoch, pos = st["step"], st["epoch"], st["pos"]
        random.setstate(st["rng_py"])
        np.random.set_state(st["rng_np"])
        torch.set_rng_state(st["rng_torch"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        print(f"resumed at step {step} (epoch {epoch}, pos {pos})", flush=True)
    else:
        random.seed(args.seed)
        np.random.seed(args.seed)
    perm_gen = torch.Generator().manual_seed(args.seed + epoch)
    perm = torch.randperm(N, generator=perm_gen)

    levels = net.levels
    rates = corruption_rates(len(levels), args.corrupt_hi, args.corrupt_lo)
    rate_per_pos = torch.cat([torch.full((l,), r) for l, r in zip(levels, rates)]).to(dev)
    vocab = torch.tensor(net.vqvae_local[0].vq.vqvae_vocab_sizes, device=dev)
    vocab_per_pos = torch.cat([torch.full((l,), int(v)) for l, v in zip(levels, vocab.tolist())]).to(dev)

    accum = args.global_batch // args.micro_batch
    assert accum * args.micro_batch == args.global_batch
    power = PowerWatch(log_path=out / "power.csv").start()
    stop_file = out / "STOP"
    started = last_save = time.time()
    log = open(out / "train-log.jsonl", "a", encoding="utf-8")
    reason = "done"
    seqs_since, t_since = 0, time.time()
    torch.cuda.reset_peak_memory_stats()

    def checkpoint():
        _save(ckpt_path, {"model": net.state_dict(), "opt": opt.state_dict(), "step": step,
                          "epoch": epoch, "pos": pos, "rng_py": random.getstate(),
                          "rng_np": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                          "rng_cuda": torch.cuda.get_rng_state()})
        if step in args.milestones_set:
            _save(out / f"step-{step:06d}.pt", {"model": net.state_dict(), "step": step})

    try:
        while step < args.updates:
            lr = lr_at(step, args.updates, args.lr, args.lr_floor, args.warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            tot_loss = tot_acc = 0.0
            for _ in range(accum):
                if pos + args.micro_batch > N:
                    epoch, pos = epoch + 1, 0
                    perm = torch.randperm(N, generator=torch.Generator().manual_seed(args.seed + epoch))
                idx = perm[pos:pos + args.micro_batch]
                pos += args.micro_batch
                if args.augment:
                    ip = idx.to(dev)
                    puz, sol = augment_grids(tr_puz[ip], tr_sol9[ip])
                    prefix = grids_to_tokens(puz, puzzle=True)
                    with torch.no_grad():
                        codes = tk.vqvae.encode(grids_to_tokens(sol, puzzle=False))
                else:
                    prefix, codes = tr_prefix[idx].to(dev), tr_codes[idx].to(dev)
                inp_codes = codes
                if args.corrupt_hi > 0 or args.corrupt_lo > 0:
                    mask = torch.rand(codes.shape, device=dev) < rate_per_pos
                    rnd = (torch.rand(codes.shape, device=dev) * vocab_per_pos).long()
                    inp_codes = torch.where(mask, rnd, codes)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = build_inputs(net, tk, prefix, inp_codes)
                    logits = net(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), codes.reshape(-1))
                (loss / accum).backward()
                tot_loss += loss.item() / accum
                tot_acc += (logits.argmax(-1) == codes).float().mean().item() / accum
                if args.duty_sleep > 0:  # power duty cycle (owner's UPS); .item() above already synced
                    time.sleep(args.duty_sleep)
            if not math.isfinite(tot_loss):  # diverged: keep the last good last.pt, stop the chain
                reason = "nonfinite"
                break
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            step += 1
            seqs_since += args.global_batch
            if step % args.log_every == 0 or step == 1:
                dt = time.time() - t_since
                rec = {"step": step, "loss": round(tot_loss, 5), "acc": round(tot_acc, 5), "lr": lr,
                       "seq_per_s": round(seqs_since / dt, 1), "epoch": epoch,
                       "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       "power_peak_w": power.peak, "elapsed_min": round((time.time() - started) / 60, 2)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
                seqs_since, t_since = 0, time.time()
            if step in args.milestones_set or step == args.updates:
                checkpoint()
                last_save = time.time()
                ex, n = greedy_exact(net, tk, dv_prefix, dv_sol)
                # Eval roughly doubles reserved CUDA memory (4.3 -> 8.6 GiB); on the 10 GB Windows card
                # that pages to system RAM and slows training ~2.5x until the process ends.
                torch.cuda.empty_cache()
                rec = {"step": step, "dev_greedy_exact": ex, "dev_n": n}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
            if power.tripped:
                reason = "power"
                break
            if stop_file.exists():
                reason = "stop_file"
                break
            if (time.time() - started) / 60 >= args.max_minutes:
                reason = "max_minutes"
                break
            if time.time() - last_save >= args.save_minutes * 60:
                checkpoint()
                last_save = time.time()
    finally:
        power.close()
        if reason != "nonfinite":
            checkpoint()
        end = {"event": "chunk_end", "reason": reason, "step": step, "power_peak_w": power.peak,
               "minutes": round((time.time() - started) / 60, 2)}
        log.write(json.dumps(end) + "\n")
        log.close()
        print(json.dumps(end), flush=True)
    if reason == "done":
        (out / "DONE").write_text(str(step), encoding="utf-8")
    return STOP_EXIT[reason]


def cmd_eval_released(args) -> int:
    """Greedy of the released hard model on a train-data dev split (milestone reference)."""
    import torch
    cfg, tk, net = load_released("sudoku/hard", args.device)
    prefix, sol = load_split(ROOT / ".local" / "artifacts" / "sudoku-train" / args.data / "dev.jsonl")
    ex, n = greedy_exact(net, tk, prefix, sol)
    print(json.dumps({"released_hard_dev_greedy_exact": ex, "n": n, "data": args.data}))
    return 0


def cmd_eval_test(args) -> int:
    """Greedy exact on the released hard test boards (first --n), per puzzle, for one checkpoint.
    --ckpt is 'released' or a .pt saved by this trainer. Writes --out (JSON with per-item results)."""
    import torch
    from models.next_concept import NextConceptTransformer
    cfg, tk, net = load_released("sudoku/hard", args.device)
    if args.ckpt != "released":
        net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).to(args.device)
        # Our own checkpoint (written by cmd_train), not untrusted input.
        net.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False)["model"])
    puzzles, solutions = released_sudoku("hard")
    n = min(args.n, len(puzzles))
    P = net.prefix_len
    prefix = torch.tensor([list(puzzles[i])[:P] for i in range(n)])
    sol = torch.tensor([list(solutions[i]) for i in range(n)])
    net.eval()
    hits = []
    with torch.no_grad():
        for s in range(0, n, args.batch_size):
            g = net.generate(None, prefix[s:s + args.batch_size].to(args.device),
                             temperature=0.0, top_k=0, top_p=1.0)
            _, zl = tk.vqvae.vq.idx_to_zhats(g, return_zlevels=True)
            grid = tk.vqvae.decoder(zl[-1]).argmax(-1).cpu()
            hits += (grid == sol[s:s + args.batch_size]).all(1).tolist()
    out = {"ckpt": args.ckpt, "n": n, "exact": sum(hits), "rate": sum(hits) / n, "hits": hits}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("ckpt", "n", "exact", "rate")}))
    return 0


def t0_gate(ours: list[bool], ref: list[bool], reps: int = 10000, seed: int = 20261204) -> dict:
    """Pre-registered T0 gate (plan §3.2): pass if ours >= ref - 3.0 points and the lower bound of the
    paired 95% bootstrap interval of (ours - ref) is above -5.0 points."""
    import random
    assert len(ours) == len(ref)
    n = len(ours)
    diff = [int(a) - int(b) for a, b in zip(ours, ref)]
    rng = random.Random(seed)
    boots = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    d = sum(diff) / n
    lo, hi = boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]
    return {"n": n, "ours": sum(ours) / n, "ref": sum(ref) / n, "diff_points": 100 * d,
            "ci95_points": [100 * lo, 100 * hi], "pass": 100 * d >= -3.0 and 100 * lo > -5.0}


def cmd_gate(args) -> int:
    ours = json.loads(Path(args.ours).read_text(encoding="utf-8"))
    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    res = t0_gate(ours["hits"], ref["hits"])
    res.update(ours_ckpt=ours["ckpt"], ref_ckpt=ref["ckpt"])
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("parity")
    pp.add_argument("--device", default="cpu")
    pp.add_argument("--n", type=int, default=200)
    pp.add_argument("--batch-size", type=int, default=25)
    pt = sub.add_parser("train")
    pt.add_argument("--run-id", required=True)
    pt.add_argument("--data", required=True, help="dir under .local/artifacts/sudoku-train")
    pt.add_argument("--init", choices=("scratch", "released"), default="scratch")
    pt.add_argument("--updates", type=int, default=10000)
    pt.add_argument("--global-batch", type=int, default=1024)
    pt.add_argument("--micro-batch", type=int, default=128)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--lr-floor", type=float, default=3e-5)
    pt.add_argument("--warmup", type=int, default=1000)
    pt.add_argument("--weight-decay", type=float, default=0.01)
    pt.add_argument("--grad-clip", type=float, default=1.0)
    pt.add_argument("--corrupt-hi", type=float, default=0.75)
    pt.add_argument("--corrupt-lo", type=float, default=0.25)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--train-limit", type=int, default=0)
    pt.add_argument("--augment", action="store_true",
                    help="per-sample Sudoku symmetry augmentation (digits, rows/cols, bands/stacks, transpose)")
    pt.add_argument("--milestones", default="2500,5000,10000")
    pt.add_argument("--log-every", type=int, default=25)
    pt.add_argument("--save-minutes", type=float, default=15)
    pt.add_argument("--max-minutes", type=float, default=120)
    pt.add_argument("--duty-sleep", type=float, default=0.0,
                    help="seconds to pause after each micro-batch, to cap average GPU power")
    pe = sub.add_parser("eval-released")
    pe.add_argument("--data", required=True)
    pe.add_argument("--device", default="cuda")
    et = sub.add_parser("eval-test")
    et.add_argument("--ckpt", required=True, help="'released' or a .pt from this trainer")
    et.add_argument("--out", required=True)
    et.add_argument("--n", type=int, default=2000)
    et.add_argument("--batch-size", type=int, default=250)
    et.add_argument("--device", default="cuda")
    pg = sub.add_parser("gate")
    pg.add_argument("--ours", required=True)
    pg.add_argument("--ref", required=True)
    args = p.parse_args(argv)
    if args.cmd == "train":
        args.milestones_set = {int(x) for x in args.milestones.split(",") if x}
    return {"parity": cmd_parity, "train": cmd_train, "eval-released": cmd_eval_released,
            "eval-test": cmd_eval_test, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
