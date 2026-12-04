# Training plan (design; owner decisions recorded 2026-12-03)

Status: draft for owner review, 2026-12-03. Nothing in this document has been run. No GPU job is started by it.

## 1. Goal and stages

Goal: build a small, checked training pipeline for NCM on the RTX 3080 (10 GB), then use it to answer one question the released checkpoints cannot: does training on fewer clues fix the Sudoku failure that P1.7 found?

| Stage | What | Why | Gate to next stage |
|---|---|---|---|
| T-1 Parity | No training. Run the released Sudoku-hard generator through our trainer's input builder (teacher forcing) and our own greedy decode. | Finds wiring bugs (prefix, `idx_to_ncm_input`, level order) before any GPU-hours go into training. | Our greedy decode equals upstream `generate()` grid for grid on 200/200 puzzles, and level-0 logits from our input builder match those inside `generate()` within fp32 tolerance. Teacher-forced accuracy is reported as a number, not a gate. |
| T0 Reproduce | Retrain a Sudoku-hard generator from scratch on newly generated 30-clue puzzles, with the paper recipe, on the frozen released hard tokenizer. Optional T0-tok: retrain the tokenizer too. | Shows that our trainer can reach the released model's accuracy. | Pre-registered non-inferiority test (Section 3.2). |
| T1 New model | Generator trained on 23-30 clue puzzles. Main variant: fine-tune from the released hard generator. Second variant: from scratch, only if T0 passes. | P1.7: clue count is the failure axis. | Pre-registered tests on x25, ext23, and the 30-clue test (Section 3.3). |
| T2 Text (optional) | Fine-tune the released WMT14 generator with its frozen released tokenizer. Do not train WMT14 from scratch. | WMT14 is the only text task where our semantic judges hold up. | Owner defines the question first; only after T0 and T1. |

The approach puts Sudoku first because it is exactly verifiable. The models are small (generator 25.46M, tokenizer 14.90M; paper Table 6 and Table 5). We also counted 25,457,600 floating-point generator weights in `sudoku/hard/generator.pt`. Easy, medium and hard are separate models: the three `tokenizer.pt` files have different SHA-256 hashes. The three released test sets share the same 2000 solved grids and have exactly 40, 35 and 30 clues (counted from `.local/artifacts/datasets/sudoku/*/puzzles.pickle`).

**Key simplification:** the Sudoku VQ-VAE encodes only the 89-token solution. The puzzle enters the generator as a 91-token raw-token prefix (`raw_token_prefix: true`, `prefix_len: 91` in the released `config.yaml`; tokenizer `context_length: 89`). The tokenizer therefore does not depend on clue count. T0 and T1 can use the released hard tokenizer unchanged. This removes the tokenizer-gap risk from both stages.

## 2. Code source decision

**Official training code.** There is none at our pin `c70274273f48`. There is also none on upstream `main`: the tree listed with `gh api repos/HazyResearch/ncm/git/trees/main?recursive=1` on 2026-12-03, last commit `af2cf6f` of 2026-11-29, has no train or loss script. Issue #10 (https://github.com/HazyResearch/ncm/issues/10) asked "Will you be adding the training code?". The maintainer, Kumbong, answered "Yes." on 2026-10-21, with no date given. So the author has promised training code, but it has not been released. The task brief said the author confirmed there is none; that is not quite what the issue says. Whether to wait for it is owner decision 2.

**What the pinned upstream code already has** (`.local/upstream/ncm/models/`):
- Full training forward pass: `NextConceptTransformer.forward` returns logits for every level.
- VQ-VAE `forward` with `vq_loss`, EMA codebook updates, nested "fine drop", `kmeans_init_level` and dead-code restart.

**What it does not have:** the training loop, data pipeline, code corruption, per-level loss weighting, optimizer and schedule.

**Upstream bug that matters for tokenizer training.** Upstream PR #20, merged after our pin, changes `ema_cluster_size_i` initialisation from zeros to ones. With zeros, unused codes blow up on the first EMA update unless `kmeans_init_level` or restarts are used. T0-tok must apply this fix or call `kmeans_init_level`.

| | Own minimal trainer on the pinned upstream model code | Adapt janlu89/ncm-12gb |
|---|---|---|
| Licence | Upstream MIT (`.local/upstream/ncm/LICENSE`) | Code MIT (repo README) |
| Fits Sudoku config | Yes. We build the inputs that `generate()` uses. | No. `generator/stage2.py` asserts `predict_level0` false and `query_level0` false, and always uses an EOS prefix. The Sudoku configs set `query_level0: true` with a 91-token puzzle prefix. WMT14 sets `predict_level0: true`. |
| Fidelity to the paper | We follow Tables 5 and 6 and list each guess (Section 4). | Its own recipe differs from the paper: constant corruption 0.5 and lr 1e-3 (README). It targets unconditional TinyStories only. |
| Fit to 10 GB | Sudoku generator is small (estimate: micro-batch 64-128 fits; see 3.2). | Measured 5.8-7 GiB on a 12 GB card for an 88.6M generator. Not relevant to our model sizes. |
| Windows | We use plain PyTorch SDPA, which works now. `torch.compile` is optional. | v0.1 ran on Windows 10. It uses FlexAttention, `torch.compile` and `triton-windows`. |
| Effort | Estimate: about 400-600 lines plus tests. | Rewrite of the loss and input path, plus Italian-named internals to learn. Likely no less work. |

**Recommendation:** write our own minimal trainer on the pinned upstream model code. Borrow janlu89's operational pattern under MIT with attribution:
- atomic checkpoints every N minutes;
- a `STOP` file that saves and exits;
- resume by rerunning the same command;
- a log check for missing steps.

A third reconstruction, ronantakizawa/ja-ncm, is linked in issue #10. Its URL returned 404 on 2026-12-03, so it was not evaluated.

## 3. Stages in detail

### 3.0 Shared trainer design

- **Inputs.** Encode solved grids once with the frozen tokenizer (`vqvae.encode`) and store the codes on disk. This is about 48k × 322 codes, a few MB. Build generator inputs with `vq.idx_to_ncm_input`. Build the prefix exactly as `generate()` does for `raw_token_prefix`. No DataLoader workers are needed, which avoids Windows spawn issues.
- **Loss.** Cross-entropy on clean target codes, over all levels: `query_level0: true` makes level 0 a target. Per-level weighting is not given in the paper. Default: uniform per code. See Section 4.
- **Code corruption.** Corrupt inputs only. Replace a code with a uniform random code from the same level. Paper Appendix F.3 chose a linear decreasing rate across levels with mean 0.50, but measured it on TinyStories only. Default: the same schedule for Sudoku.
- **Precision.** BF16 autocast. The paper says "BF16 mixed-precision and torch.compile", seed 42 (Appendix C). Keep the VQ in fp32: upstream casts `z.float()`. `torch.compile` is off by default on Windows.
- **Checkpoints.** Save every 15 minutes of wall time and at fixed update milestones. Each checkpoint holds model, optimizer, scheduler step, RNG states (python, numpy, torch, CUDA), data order (permutation seed and position) and a config hash. Write to a temporary file, then `os.replace`. Keep the last 2 checkpoints plus milestones.
- **Kill and resume.**
  - The job runs in the background through `scripts/run_gpu_queue.ps1`, with `runs/gpu-job.pid`.
  - Soft stop: create `runs/<run>/STOP`. The job saves and exits within one step.
  - Hard stop: `taskkill /T /F` on the PID file loses at most 15 minutes of work.
  - Each launch also stops itself after `--max-minutes` (default 120). The next chunk is a separate launch that resumes from the last checkpoint.
  - A resumed run is not bit-identical (janlu89 notes the same). We record this.
- **Power check.** The first smoke run logs `nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv -lms 500` and stops itself if draw stays above an owner-set threshold. One training job at full load may draw more than the three eval lanes did (about 200-240 W, OK on the UPS). If it does, we have two levers: a smaller micro-batch, or a duty cycle (sleep between steps). The power limit is not changed.
- **Evaluation.** Reuse `scripts/sample_candidates.py` and `scripts/analyze_phase1.py`.
  - Required change: `sample_candidates.py` hard-wires `.local/artifacts/checkpoints/<task>` and calls `verify_p0a`. It needs a `--checkpoint-dir` option for non-pinned checkpoints, which records their SHA-256 in the manifest instead of checking the pin list.
  - This is a small, separate code change.

### 3.1 T-1 parity (no training)

- **GPU.** Under 0.2 GPU-h (estimate). It can also run on CPU for a subset.
- **Data.** Released hard test, puzzles 0-199.
- **Gate checks:**
  - our greedy level-by-level decode matches upstream `generate()` grid for grid on 200/200;
  - level-0 logits from our input builder equal those computed inside `generate()` within fp32 tolerance.
- **Reported, not gated:** teacher-forced per-level argmax accuracy on solution codes (it will be high but below 100%, because greedy solves 84.5%).
- **Smoke checks:**
  - a 50-step training smoke on 1,000 puzzles, where loss decreases and checkpoint save and resume works (kill and resume once on purpose);
  - measured seq/s, peak memory and power at micro-batch 64 and 128.
- **Output.** The measured throughput replaces the estimates below.

### 3.2 T0 reproduce (Sudoku hard)

**Data**
- **Source.** The NCM paper says it follows the S-FLM setup, citing ref. [50]: Deschenaux and Gulcehre, arXiv 2605.11125. S-FLM: "We use 48k training and 2k validation puzzles (no overlap), each with a unique solution". Clue levels are 40/35/30, generated with https://github.com/alicommit-malp/sudoku (MIT; unique solutions; clue count settable, minimum 17).
- **Inference, not verified:** the released 2000 test boards are that 2k validation set. Our 48k will be newly generated, not the authors' 48k, so parity is statistical, not exact.
- **Generation.** 48,000 30-clue puzzles plus a 500-puzzle dev set, made on CPU.
- **Contamination guard.** Exclude any solved grid equal to one of the 2000 released solution grids. x25 is built from those grids. Also exclude the ext23 and ext30 grids.
- **Augmentation.** Not stated in the paper. Default: none.
- **Training-set size.** Owner decision 3.

**Recipe (Table 6, Sudoku column) and 10 GB adaptation**

| Item | Paper | Ours |
|---|---|---|
| Updates | 50,000 | Full cosine schedule over 50,000, run in chunks (see budget) |
| Global batch | 1,024 | Micro-batch 64-128 × accumulation 16-8 (set by T-1 memory measurement) |
| Peak / floor learning rate | 3e-4 / 3e-5 | Same |
| Warmup | 1,000 | Same |
| AdamW β1, β2 | 0.9, 0.99 | Same |
| Weight decay | 0.01 | Same |
| Gradient clipping | 1 | Same |
| Dropout | 0.1 | 0.1 (released hard `config.yaml` also says 0.1) |
| Precision | BF16 + compile | BF16, compile off (Windows) |
| Architecture | 8 blocks, width 512, 8 heads, P=91, RoPE 1e4 | Released hard `config.yaml` unchanged |

50,000 × 1,024 = 51.2M sequences over 48k puzzles, about 1,070 epochs. Accuracy may plateau well before the end.
- A cosine schedule cut early is not a short schedule.
- So we either run the full 50k cosine in chunks, or pre-register a shorter schedule (e.g. 10k updates, cosine to the floor) as a named deviation.
- Default: run the 10k-update schedule first (T0a). Run the full 50k (T0b) only if T0a fails the gate and the owner approves.

**GPU-hour estimate (estimate; T-1 measurement replaces it)**

Training FLOPs per sequence ≈ 6·N·T + 12·n_layer·T²·d.
- Sudoku: N ≈ 25.4M effective weights, T = 413 positions (from the `attn_mask_for_masking` shape in the released checkpoint: 91 prefix + 322 level positions), n_layer 8, d 512.
  - 6·25.4e6·413 = 6.3e10, plus 12·8·413²·512 = 8.4e9, so about **7.2e10 FLOPs per sequence**.

Method A, scale from janlu89:
- Their 5,529,600-text generator runs took 13.9-15.4 h on a 3080 Ti, about **105 seq/s**.
- That model: 88.6M parameters, of which about 54M are used per position (only one 4096×768 head per position), and T = 641 (TinyStories `manual_levels` sum 641, `prefix_len` 1, `query_level0` false). That is 6·54e6·641 + 12·12·641²·768 ≈ 2.5e11 FLOPs per sequence.
- Sudoku is about 3.5× cheaper per sequence, so about 370 seq/s on a 3080 Ti, or about **315 seq/s on a 3080** (×0.85 for the slower card).
- Caveats: their v0.3 generators may be looped (16 applied layers), and they use FlexAttention and compile. Hence the wide range.

Method B, FLOPs: 51.2M sequences × 7.2e10 = 3.7e18 FLOPs. At 15-25 TFLOP/s achieved BF16 on a 3080, that is 41-68 h.

| Run | Sequences | GPU-h estimate (central, range) |
|---|---|---|
| T0a: 10k updates × 1,024 | 10.24M | 9 h (8-19 h) |
| T0b: full 50k × 1,024 | 51.2M | 45 h (40-95 h) |
| T0-tok (optional): 10k × 1,024 tokenizer (Table 5) | 10.24M × 89 tokens | 2 h (1-5 h) |
| Evaluation per checkpoint: dev greedy plus test greedy over 2000 | – | under 0.5 h |

Run in chunks of at most 2 h. T0a is about 5 chunks.

**Milestone evaluations.** At 2.5k, 5k and 10k updates, greedy on the 500 dev puzzles. The released hard model is also scored on the same dev set once, as the reference. The test set is touched once, at the end.

**Pre-registered success criterion (T0):**
- Reference: released hard greedy on all 2000 hard test puzzles. Our P1.6 number is 84.5% on the first 200; the full 2000 run costs minutes and must be done first.
- Pass if the retrained model's greedy solve rate on the 2000 puzzles is at least the reference minus 3.0 points, and the lower bound of the paired 95% bootstrap interval of the difference is above −5.0 points.
- One training seed: this does not measure seed-to-seed variance; we state that in the report.

### 3.3 T1 fewer clues

- **Data.**
  - 48k new solved grids, each thinned to a clue count drawn uniformly from 23-30 while the solution stays unique (CPU).
  - Random thinning often cannot reach low clue counts (x25 lost 28 of 200 grids at 25), and the alicommit generator returns at least the target. Rule: draw new grids until each target count is reached exactly. Record the achieved clue histogram and the number of discarded grids in the manifest. Selection bias: the low-clue puzzles kept may be easier than average; we report this.
  - Same contamination guard as T0.
  - Dev set: 500 puzzles at 25 clues and 500 at 23-27 clues, also newly generated, used for checkpoint choice.
  - x25 and ext23 (`.local/artifacts/phase1-ext/prepared/`) are touched once, at the end.
- **Tokenizer.** Released hard tokenizer, unchanged (see Section 1).

| Variant | Init | Budget | GPU-h estimate |
|---|---|---|---|
| T1a (main) | Released hard generator | 5k updates × 1,024, lr 1e-4 peak, 250 warmup, cosine to 1e-5 (deviation: fine-tune lr is our choice, not in the paper) | 4.5 h (4-10 h) |
| T1b (only if T0 passes) | Scratch | Same as T0a | 9 h (8-19 h) |
| Evaluation | – | Greedy plus K=64 at frozen settings (T=2.1, top_p 0.95) on x25 (172) and ext23 (200), greedy on the 2000-puzzle 30-clue test | about 1 h per model (estimate from P1 timings) |

**Pre-registered success criteria (T1)**
1. Greedy on x25 at least 15 points above the released model's 43.0%, with the paired 95% interval above 0.
2. Greedy on ext23 at least 10 points above the released model's 9.5%, with the paired 95% interval above 0.
3. Regression check: greedy on the 30-clue hard test (2000 puzzles) no more than 3 points below the released model.

The matched-compute question:
- Compare T1 greedy (1 sample) against the released model's majority-of-64 (72.1% on x25) and best-of-64 (85.5%).
- Report whether training closes more of the gap than K=64 sampling.
- Also report T1 at K=64.

### 3.4 T2 WMT14 de-en (optional, larger)

**Not from scratch.** At the paper recipe it is far too costly, all estimates:
- Generator, Table 6: 150,000 × 2,048 = 307M pairs. T ≈ 96 + 312 = 408, about 92M weights used per position. That is about 2.4e11 FLOPs per sequence and 7.5e19 FLOPs total. At 15-25 TFLOP/s achieved, that is **about 830-1,400 GPU-h**.
- Tokenizer, Table 5: 60,000 × 4,096 = 246M pieces with a 151,680-token output head, about 85-170 GPU-h.
- janlu89 also shows that a reconstructed tokenizer stays 1.10-1.39× behind the official one on generative perplexity. That gap would confound any WMT14 result.

**What T2 would be.** Fine-tune the released WMT14 generator on its frozen released tokenizer:
- 10k updates × batch 256 = 2.56M pairs, about **7-12 GPU-h** (estimate).
- Fits 10 GB with micro-batch 16-32 and accumulation (estimate; 120M parameters).
- The training target is still to be defined by the owner, for example a robustness or domain question analogous to T1.

**Unverified.**
- The paper says WMT14 and XSum generators are "initially trained with unpaired text, then with source–target pairs". The length of that unpaired phase and its text source are not stated.
- The WMT14 de-en training-pair count (about 4.5M in common copies) was not checked in this session.

**Evaluation.**
- Existing sacreBLEU and chrF path.
- Frozen Jev protocol only where the semantic-evaluation document allows it.
- Any judge spend needs a separate approved cap.

## 4. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Recipe ambiguity | Our model may miss parity for reasons other than bugs. | T-1 parity first. List each guess in the run spec and change one guess at a time. Known gaps: (a) Sudoku corruption rates (F.3 covers TinyStories only); (b) per-level loss weighting not stated; (c) Table 6 says generator dropout 0.1, but released easy `config.yaml` says 0.2 (hard 0.1), so per-model config wins; (d) data augmentation not stated; (e) our 48k puzzles are not theirs. Not a conflict: Table 5 "encoder blocks 0" matches the code, where `n_layers` is the decoder head count (`models/vae.py`: "n_layers is the head count here, not a depth"; Table 5 lists 4 decoder heads for Sudoku). |
| Tokenizer gap | A retrained tokenizer can be worse than the official one (janlu89: 1.10-1.39× Gen. PPL on TinyStories). | T0, T1 and T2 all use released tokenizers. T0-tok is optional and judged separately (reconstruction exactness on test grids). |
| UPS overload, long runs | A 40-95 h full T0b run is days at full load. | Chunks of at most 2 h, checkpoint every 15 min, STOP file, PID-file tree kill. Power logged in T-1 with a stop threshold. Duty cycle or smaller micro-batch if draw is too high. One training lane at a time; no eval lanes in parallel with training unless the measured total stays within the known-OK range. |
| Windows | `torch.compile` and FlexAttention need Triton (`triton-windows`, unofficial). DataLoader workers use spawn. Windows Update reboots, sleep and atomic-replace failures can occur when antivirus or indexing holds a file. The path contains a space (`Max F`). | Eager SDPA (upstream path), no DataLoader workers (codes held in GPU memory), retry on `os.replace`, quote paths, check Windows Update active hours and the sleep setting before long chunks. |
| Upstream EMA init bug | Tokenizer codebook blow-up at step 1 (PR #20). | Apply the PR #20 fix or `kmeans_init_level` in T0-tok. |
| Overfitting, about 1,000 epochs | Dev accuracy peaks early, then falls. | Milestone dev evaluations. Choose the checkpoint on dev only. |
| Test reuse | x25, ext23 and the 2000 test become tuning sets. | Separate generated dev sets. Test sets read once per pre-registered model. |
| Licences | Sudoku-extreme has no stated licence. | Evaluation only, not redistributed (as in P1.7). Never train on it. Training data comes from the MIT alicommit generator, our own code, or released NCM grids only as an exclusion list. Licences of the NCM Hugging Face weights and data, and of WMT14 training data, were not checked here; check before T2 or any release of trained weights. |
| Official code arrives mid-work | Our trainer becomes redundant or conflicts with theirs. | Re-check upstream before each stage. If it lands, rerun T-1 parity with it and compare. |

## 5. Owner decisions needed

1. Approve T-1 (trainer code, parity check, smoke and power test; under 1 GPU-h) and the `--checkpoint-dir` change to `sample_candidates.py`.
2. Build our own trainer now, or wait for the promised official training code (issue #10, "Yes.", 2026-10-21, no date)?
3. T0 training set: 48k puzzles (S-FLM fidelity, default) or larger?
4. T0 budget: T0a (10k updates, about 9 h estimated, in chunks of at most 2 h) first, with T0b (about 45 h) only on a second approval?
5. Retrain the tokenizer as well (T0-tok, about 2 h), or keep released tokenizers only?
6. T1: approve T1a (fine-tune, about 4.5 h), the 23-30 clue range, and the success thresholds in 3.3.
7. Power: the draw threshold for the auto-stop, allowed hours for chunks, and whether one training lane may run beside eval lanes.
8. T2: go or no-go after T1, and which question a WMT14 fine-tune should answer.

### Owner answers (2026-12-03)

1. T-1 and the `--checkpoint-dir` change: **approved**.
2. Build our own trainer now: **yes**.
3. Training set: **48k puzzles for now**.
4. T0a first, T0b only on a second approval: **agreed**.
5. Tokenizer retrain (T0-tok): **approved**.
6. T1a, the 23-30 clue range and the 3.3 thresholds: **approved**.
7. Power: the owner reports that three eval lanes at about 89% GPU utilisation (about 240 W) did not trip the UPS.
   - Auto-stop: draw above **260 W** for 10 seconds, measured with a 500 ms sample interval.
   - No hour limit was stated.
   - Training runs beside eval lanes only if the measured total stays within that envelope.
8. T2: **deferred**; revisit after T1.

## 6. Addendum (2026-12-04): T0a result, augmentation, and the next runs

### 6.1 T0a result: fail by memorization

T0a (run `t0a-v1`, 10k updates, no augmentation) finished on 2026-12-04 with no power stop.

| Step | Train loss | Dev greedy exact (500) |
|---:|---:|---:|
| 2,500 | 0.58 | 52 (10.4%) |
| 5,000 | 0.41 | 36 (7.2%) |
| 7,500 | 0.35 | 31 (6.2%) |
| 10,000 | 0.33 | 28 (5.6%) |
| Released hard model, same dev set | – | 450 (90.0%) |

- The test gate needs the released score minus 3 points, so T0a fails. The 2,000-puzzle test set was not run for T0a: the dev result already rules a pass out, and the test set stays untouched for T0a-aug.
- **Cause: memorization, not a trainer bug.** Evidence:
  - Under our loss, with no updates, the released model scores 0.25 on train and 0.25 on dev. T0a at 10k scores 0.28 on train and 1.11 on dev. Level-0 accuracy is 99.4% on train and 57% on dev.
  - Fine-tuning the released model with our trainer at lr 1e-4 kept dev at 447-452/500 over 188 updates.
  - An independent code review (Fable) found the training step consistent with upstream `generate()`. It found no defect that would explain the result.
- T0a ran about 213 epochs over 48k fixed grids with no augmentation, which was our default (§3.2 "Augmentation: not stated; default none").

### 6.2 Deviation: Sudoku symmetry augmentation (owner-approved 2026-12-04)

- `ncm_trainer.py train --augment` draws a fresh symmetry per sample and applies the same symmetry to the puzzle and its solution:
  - digit relabel of 1-9 (blank 0 stays fixed);
  - row permutation within bands, and band permutation;
  - column permutation within stacks, and stack permutation;
  - transpose with probability 0.5.
- Targets are encoded per micro-batch by the frozen tokenizer. Dev and test sets are never augmented.
- Checks:
  - unit tests confirm valid grids, clue/solution consistency, and token layout identical to `grid_tokens`;
  - the released model's loss on augmented batches is 0.29, the same as on original batches;
  - Fable's round-trip check passed 600/600.
- Cost: about 8% throughput.

### 6.3 Trainer fixes (no recipe change)

- `torch.cuda.empty_cache()` after each dev eval. Eval doubled reserved memory to 8.6 GiB on the 10 GB card, and training then ran about 2.5× slower until the chunk ended.
- Power guard fails closed: 20 consecutive failed `nvidia-smi` reads (about 10 s) count as a power stop.
- Non-finite loss stops the chain (exit 6) without overwriting `last.pt`.
- Not changed, to keep T0a-aug a one-variable comparison with T0a: the VQ input path still runs under bf16 autocast, and the corruption scheme is unchanged.

### 6.4 Runs

| Run | Data | Init | Recipe | Wall-clock estimate | Status |
|---|---|---|---|---|---|
| T1a-aug (`t1a-aug-v1`) | t1-c23to30-48k | Released | §3.3 T1a + `--augment` | about 9.5 h | Running since 2026-12-04 12:27 |
| T0a-aug | t0-c30-48k | Scratch | T0a + `--augment` | about 19 h | Prepared; starts after T1a, on owner go-ahead |
| T1b-aug | t1-c23to30-48k | Scratch | T0a-aug recipe | about 19 h | Only if T0a-aug passes (§3.3) |

- Estimates use measured throughput: about 150 seq/s with augmentation and the 0.05 s duty sleep, about 6.8 s per 1,024-sequence update. They replace the 9 h central estimates in §3.2-3.3.
- The pre-registered criteria in §3.2 and §3.3 are unchanged. T0a-aug is judged once on the 2,000 hard test puzzles, against released greedy on the same 2,000.

## Sources

Tables 5 and 6 were read through a web-fetch tool, not from the PDF. A second, verbatim fetch of the Sudoku column gave the same values. The parameter counts match our local counts. Check the PDF once before configuring T0.


- Paper: https://arxiv.org/abs/2610.14162 (HTML v1): Tables 4-6, Section 4.4, Appendix C, Appendix F.3.
- S-FLM Sudoku setup: https://arxiv.org/html/2605.11125 (Section on Sudoku; Appendix C.3: 20k steps, batch 256, lr 3e-4 for their models).
- Puzzle generator: https://github.com/alicommit-malp/sudoku
- janlu89 reconstruction: https://github.com/janlu89/ncm-12gb (README, `REPRODUCING.md`, `generator/stage2.py`, `generator/train_generator.py`).
- Upstream issue #10 and PR #20: https://github.com/HazyResearch/ncm/issues/10, https://github.com/HazyResearch/ncm/pull/20
- Local: `.local/upstream/ncm/models/{next_concept,quant,vqvae}.py`, `.local/artifacts/checkpoints/*/config.yaml`, `docs/results/phase1-report.md` (P1.6, P1.7), `docs/superpowers/specs/2026-12-03-sudoku-harder-design.md`, `docs/environment.md`.
