# Tiny SRAM-resident specialist models: methodology

Scope: how to decide a task deserves a tiny model, and how to train it with RL against a verifier. Domain-agnostic on purpose. Numbers come from the runs in this folder.

## 1. The core idea

A model small enough to live entirely in on-chip cache stops being bound by memory bandwidth. Here: ~8.6M params INT8 = ~8.6 MB, pinned in the B70's L2. Measured: L2 reads 3365 GB/s vs 551 GB/s from GDDR6 (6.1x). Every decode step re-reads all weights, so decode speed is roughly weights / bandwidth, and a tiny model on L2 decodes extremely fast.

Two numbers that must never be mixed up:
- Throughput (batched): the engine sustained ~21k tok/s while also doing RL bookkeeping; ~400 req/s at batch 1024. A ~1M tok/s decode figure is an aggregate batched target, not something measured in these runs, and not one request.
- Latency (batch 1): measured p50 48.9 ms, p99 219 ms for ~200 tokens. Any CPU rule or library at microseconds beats that.

So the model is a throughput machine. It wins when you need millions of cheap guesses, not one fast answer.

## 2. Finding what is worth a tiny model (the filter)

Run a candidate through these gates in order. Kill it at the first no.

1. Cheap exact verifier exists. You can score any output right/wrong (or dense 0..1) in microseconds, deterministically, with no human and no big model. No verifier = no RL = no tiny model. This is the gate that matters most.
2. Checking is far cheaper than generating, and the guess space is huge. The model's job is to put probability mass on the good region so you check fewer guesses.
3. Output is short and in a closed grammar. ~500 tokens of context, small vocab. Anything needing long context or open-world knowledge cannot fit in 8 MB.
4. You need volume or a loop. Value comes from millions of attempts, or from sitting inside a propose -> verify -> learn cycle thousands of times. One call per user action is not enough reason.
5. A cheap incumbent exists and is beatable. Name it before building (rules, a library, a solver, a frontier LLM call). If you cannot name it you cannot prove the model is worth it.
6. Real data exists, or real faults can be sampled. Synthetic generators are fine for training, never for the final grade (section 6).

Quick test: can you write the verifier in an afternoon and run it at 100k+ checks/sec on CPU? Verifiers here ran at >=100k/s and ~9.5M candidates/s (16 threads).

Corollary: the best fit is the model as a proposal distribution inside a search loop, with the verifier as ground truth. It never has to be right, only better than random about where to look. That regime is where tiny models earned their keep. The regime where the model must be the single final answer against a strong deterministic tool is where it lost on real data.

## 3. Architecture recipe (identical across all models)

One shared body; only vocab and sequence length change:
- d_model 256, 8 heads / 2 KV heads, d_head 32, SwiGLU d_ff 768, zero biases.
- 10 unique blocks looped pairwise to 20 effective layers (depth without extra weights).
- RoPE, pre-RMSNorm, per-head QK norm, value residual, 4 learned register tokens.
- Tied embeddings. Vocab 4096 for natural-text-like tasks, 256 for fixed-grammar tasks.
- INT8 per-output-channel weights, dynamic per-token INT8 activations, QAT for the last 15% of SFT so INT8 matches BF16 (measured gap 0.000).
- Budget: weights <= ~9 MB so the whole INT8 slab stays resident in L2. Only the weights are pinned; KV cache and activation scratch sit in normal device memory.

This exact shape and size is an arbitrary choice, not an optimum. Nothing about d_model 256, 10 blocks, 8.6M params was derived; it was picked as a comfortable fit. The B70 reports a 24 MiB L2 (global_mem_cache_size = 25,165,824 B, while the spec sheet says 32 MB), so other models fit too: wider, deeper, bigger vocab, or fewer params with more looping. Rough rule: INT8 params ~= bytes, so keep the slab under the reported L2 with headroom. Only this one shape was trained and benchmarked here, so any other size needs its own check before you trust the "resident" claim: read a buffer of your model's size vs a 256 MB buffer and confirm the bandwidth gap, then measure real decode speed. Past the L2 line, decode falls back toward GDDR numbers.

Looping blocks because parameter count is the L2 constraint, compute is not. Same shape for every specialist means hot-swap is a 10-107 ms load of a new ~8 MB blob. Section 8 covers how each stage is built so you can reshape it.

## 4. Pipeline (same shape every time)

1. Define the wire format. Compact prompt, closed-grammar output, fixed task/budget tokens. Where outputs are structured, make every token tuple legal by construction and apply the same legality mask at train time and at GPU sample time. Masking removes whole classes of failure and cuts branching factor.
2. Write the verifier first, in C++, with a dense reward. Unit-test edge cases: empty output, valid-but-trivial output must score ~0, equivalent outputs in different order must tie. Dense shaping = partial credit for prefix validity, structure fit, per-element overlap, bit/lane similarity, with a big bonus only for exact. Cost terms (speed, size, length) switch on only once exact is common, otherwise the model learns short and wrong.
3. Build a deterministic generator with difficulty tiers. Seeded so train/val/OOD are reproducible.
4. Lock an OOD set before training: different source, different instances, read-only, zero hash overlap with training, checked by script. Never select checkpoints on it.
5. Pretrain on a large mixed corpus (WSD schedule: warmup, constant, cosine cooldown on the task format). ~489k tok/s training with custom Triton + graph capture.
6. SFT on verified pairs, assistant-only loss, then QAT, then export INT8. Gate: format compliance, INT8-vs-BF16 gap, pass@k.
7. RL against the verifier (section 5).
8. Evaluate on locked OOD and on real data against incumbents (section 6).

## 5. How the RL works (what we did, esp. the superopt)

Common backbone: the engine that generates is the engine that ships. A standalone SYCL/ESIMD program keeps INT8 weights pinned in L2 and samples thousands of rollouts in parallel (counter-based Philox RNG, no Python in the loop), a CPU verifier scores them, the learner updates and pushes new weights back. 47x faster than PyTorch XPU on identical rollouts. That speed is why RL is practical at 8M params: one 200-step run was 409,600 rollouts / 20.6M generated tokens at ~420 rollouts/s.

Two RL styles were actually run, plus one that was only planned. Pick by how structured the reward is.

A. First-order GRPO/RLOO against the quantized policy (section 8.4 has the details).
- 64 prompts x 16 rollouts per step, group leave-one-out advantages, KL to the starting checkpoint, learner runs QAT fake-quant so it trains the INT8 model that ships.
- Safety: snapshot every 25 steps; roll back and halve the learning rate if a hard health metric drops for 3 steps; curriculum bumps tier when the rolling exact rate passes 0.65.
- Note: the original plan was a zeroth-order evolution strategy (low-rank perturbed copies sharing one base GEMM, leave-one-out fitness, no backprop). It was replaced by the above before it was built, so there is no ES engine in this folder. It remains a plausible option if you want to avoid backprop entirely, but it is untested here.

B. Grammar-masked clipped GRPO + search + self-distillation (the superopt loop).
- Policy samples 2048 candidates per step under the exact legality mask. Half fresh, half Go-Explore restarts: start from a prefix of a hall-of-fame elite and let the model finish it.
- Moving-record budget cap: once the best known solution costs N, the next prompt asks for N-1. The task stays hardest exactly at the frontier.
- Verifier scores everything in ~2 ms. Then CPU memetic local search (mutate/insert/delete/swap/peephole) refines the top proposals and elites, adding ~30k extra verified candidates per step.
- Anything new and verified (exact or a record) goes into the hall of fame and is replayed as supervised self-distillation, so search discoveries become weights. Group-normalized advantages clipped at +-2.5, entropy bonus against collapse.
- Reward ladder: partial shaping capped below exact (0.995), exact gets 0.85 base plus a cost bonus. Exact always beats any amount of partial.
- Net proposes, classical search polishes, hall of fame teaches the net. Neither alone was as good.

C. Cost-model flywheel with real hardware as the verifier.
- Expensive verifier (build + run on the GPU, seconds). So the tiny model is a surrogate: an 8-head bootstrapped ensemble predicting cost and validity, trained with Huber + within-group pairwise ranking loss + validity BCE.
- Each round: score the entire valid candidate space (115k configs) in L2 at hundreds of thousands per second; choose a batch by acquisition (best predicted, plus epistemic frontier = ensemble std x P(valid), plus a diversity penalty); build and measure on real hardware asynchronously while the model trains on the replay DB; add results; repeat.
- Graded by zero-shot generalization to held-out instances never seen in training (Spearman rho of predicted vs measured, top-1 and best-of-4 speedup over stock). Observed: rho 0.48 -> ~0.74, best-of-4 ~3.0-3.3x geomean on held-out shapes.

Generic recipe distilled:
- Use the cheapest verifier at each stage; put expensive truth behind a learned surrogate and let the surrogate choose what truth to buy.
- Tie curriculum to a measured pass rate, never step count.
- Keep an elite archive; feed it back both as prompts (Go-Explore) and as training targets (distillation).
- Mask illegal tokens identically in training and sampling.
- Roll back on a hard health metric on every update.
- Run RL on the quantized deployed model so what you evaluate is what ships.

## 6. Honest evaluation (we got burned, build it in from day one)

An audit of the first batch of specialists found headline numbers did not survive real data. Rules that came out of it:

- Grade on data the model's own generator did not produce. Our generator makes our own faults and the model learns its habits. On real third-party data the models lost to cheap incumbents by wide margins.
- Check OOD distinctness: count distinct answers and train overlap. One OOD set had only 6 distinct answers and ~two thirds also appeared in train.
- Never pick the checkpoint on the locked set; that turns it into validation. Keep a second untouched set for the final number.
- Report greedy and best-of-N separately. Retries inflate; production usually does not get them.
- Fight a fair baseline. Pitting a tool against inputs it was never built for makes any ratio meaningless. Run every plausible incumbent and report the strongest.
- Report clean-kept: does the model damage inputs that were already correct. A model that flags everything looks great on recall.
- RL needs its own control. Gains must clear a paired bootstrap and McNemar against the pre-RL checkpoint. Observed: +0.016 dense reward at McNemar p=0.136 in one case, zero gain in another; SFT did the work.
- Measure latency end-to-end at batch 1, not batch-amortised kernel time.

Rule of thumb from the evidence: RL paid off where the verifier was exact and search was the product (superopt, kernels). It paid little where SFT already saturated a synthetic distribution. Choose tasks for the first kind.

## 7. Go / no-go checklist before spending GPU on a new idea

- [ ] Verifier written, unit-tested, >=100k checks/s, dense reward, trivial outputs score ~0.
- [ ] Output fits <=~220 tokens in a closed grammar; a legality mask is possible.
- [ ] Strongest incumbent named, with its speed and accuracy on real data.
- [ ] Real (not self-generated) eval set identified before training; second untouched set held back.
- [ ] A reason you need millions of cheap attempts (a loop or fan-out), not one answer.
- [ ] Success number vs the incumbent decided before the run.
- [ ] Pre-RL checkpoint saved so RL gain can be measured paired.

## 8. How the engines are built (so you can reshape them)

### 8.1 Pretraining engine
- Data: pre-tokenized uint16 memmaps of fixed-length rows. If shards sit on a slow disk, run a one-time pass that rewrites rows in exact step order (verified row-for-row against the random gather), so a step becomes one sequential read. Read several steps ahead into pinned memory and copy non-blocking. Assert total rows == steps x global batch so every shard is consumed exactly once.
- Two data phases: a main mix for most steps, then a cooldown on shards that look exactly like the final task format.
- Schedule: warmup, long constant LR, then cosine decay during the cooldown only (WSD). Global batch 512 sequences x 508 tokens, AdamW lr 1.5e-3, betas 0.9/0.95, weight decay 0.1 on matrices only (norm gains, registers, gates not decayed), grad clip 1.0.
- Step: BF16 autocast on xpu. Hand-written Triton-XPU kernels for the hot ops: FlashAttention-2 with native GQA and a fused output-projection backward, RMSNorm forward/backward with the residual add fused, a QK-norm + RoPE + value-residual post-QKV kernel, a fused SwiGLU MLP, and a fused linear + cross-entropy that works in place/chunked so full logits never materialize. One micro-batch forward/backward is captured once into an XPUGraph and replayed per accumulation slot.
- Host never waits: NaN/Inf skipping happens on the GPU (fused AdamW found_inf), and loss/grad-norm come back one step late through pinned buffers. Checkpoint every 250 steps, resumable. Measured ~489k tok/s on this model.
- Fallbacks kept in the file: eager Triton without graphs, or plain torch.compile. Inductor compile threads are capped, otherwise it forks one worker per core and gets OOM-killed under a memory cgroup.
- To reuse: change the model Cfg, shard names, sequence length and vocab. Some constants are hard-coded in places (sequence length, vocab in a warm-up tensor, register slice bounds), and the Triton tile sizes were tuned for d_head 32, so re-check both when you change shape.

### 8.2 SFT + QAT + export
- Loss only on answer tokens (mask starts after a boundary token in the prompt), label smoothing 0.08, small entropy bonus. LR 2e-5 -> 2e-6 cosine, 60-step warmup, 2 epochs, global batch 128, tokenization cached to disk as ids + mask.
- QAT for the last 15% of steps: fake-quantize every linear weight per output channel (symmetric int8, straight-through estimator) and every activation per token (dynamic, symmetric int8), including the tied output head. The QAT forward is the same function used for the INT8-simulated eval, so what you test matches what the engine computes.
- Export is deterministic: a 64-byte header (magic, version, every dimension), then tensors in a fixed order, each 64-byte aligned: int8 weights with fp16 per-channel scales, fp16 norms/registers/gates. A metadata file records offsets, an optional FP32 shadow copy is written, and a SHA-256 is taken. The C++ loader checks the header against its compile-time constants and repacks weights into the VNNI layout the XMX dpas instruction wants.
- Gate before RL: INT8 vs BF16 gap on a held-out set.

### 8.3 Rollout engine (the part that makes RL cheap)
- Separate native process, not a Python extension: oneAPI's libsycl and PyTorch XPU's libsycl conflict inside one process. A small Python client spawns it, waits for READY, and talks a line protocol on stdin/stdout: LOAD <weights>, ROLLOUT <B> <max_new> <temp> <top_p> <seed> <in> <out>, LOGITS, QUIT. Bulk data moves as flat int32 binary files in /dev/shm (prompts: B, max_len, lens[B], ids[B x max_len]; outputs: B, max_new, gen_lens[B], gen_ids).
- Weights: one contiguous USM device buffer of VNNI-packed INT8, plus a small FP32 slab for scales, norms and RoPE tables.
- Every linear layer is an ESIMD dpas INT8 x INT8 -> INT32 GEMM with the dynamic per-token activation quant fused in front and FP32 dequant (+ optional residual add) fused behind. Other fused kernels: RMSNorm + quant + pack, SwiGLU + quant + pack, post-QKV (QK-norm, RoPE, value residual, KV write), single-token decode attention, and embedding lookup straight from the packed embedding.
- Flow per call: chunked prefill (64 prompts at a time) to fill the KV cache and get step-0 logits, then a decode loop running the full layer chain once per token for the whole batch. Sampling is a kernel (temperature, top-p, Philox keyed by seed/row/step, so rollouts are reproducible). Finished flags live on the device; the host checks for "all done" only every 8 steps to avoid sync stalls.
- Weight hot-reload: after each learner update, export INT8 and send LOAD (10-107 ms), so every rollout comes from the exact quantized policy being trained.
- Reshaping: model dimensions, max prompt length and max new tokens are constexpr at the top of the file and drive both buffer sizes and the template GEMM shapes (launch_dpas_gemm<K, N>). Edit those and the loader's header check together.
- Constrained decoding: a sibling copy of the engine replaces the generic sampler with a masked one (one thread per vocab entry, allowed-token set computed from the position and previous tokens). Use this whenever your output has a closed grammar; train-time masking must be identical.

### 8.4 RL learner
Per step:
1. Draw prompts from the seeded generator at the current tier. Optional hard-prompt mining: probe 4x as many prompts with a small group (G=4), keep the partially solved and hardest ones.
2. Expand each prompt into G=16 rollouts (64 x 16 = 1024) and send to the engine.
3. Score all rollouts through the C++ verifier shared library via ctypes (multithreaded, arrays in, doubles out). Length penalty is switched on only once population exact-rate > 0.5.
4. Advantages per group: leave-one-out baseline, divide by group std, zero where the group has no variance, clip to +-3.
5. Learner update in PyTorch with QAT fake-quant forward: loss = -(adv / len) * logp summed over answer tokens, + beta * KL (Schulman k3) to a frozen copy of the starting checkpoint, - entropy bonus. Drop zero-advantage rollouts, sort by length to minimize padding, micro-batch, clip grad norm at 1.0, AdamW lr 3e-5 cosine to 4e-6.
6. Export INT8, LOAD into the engine, continue.
7. Bookkeeping: tier bump when rolling-5 exact rate > 0.65; snapshot every 25 steps; rollback (restore snapshot, halve LR) if the health metric stays below threshold for 3 steps, halt after 3 rollbacks; greedy eval on the locked set every 25 steps through the same engine. Caution: our run saved the best checkpoint by the locked set, which section 6 says not to do.

Search-assisted variant (section 5B): same shape, but the verifier call is followed by CPU local search over the top proposals, and a hall-of-fame replay is mixed into the supervised/policy loss. Surrogate variant (5C): the model is a scorer trained on a replay DB instead of a sampler.

### 8.5 Porting checklist
1. Model: edit Cfg, the export header, and the engine constexprs; re-run the L2 bandwidth check.
2. Tokens: tokenizer or fixed vocab, special-token ids, the boundary token that starts the answer (loss mask) and EOS.
3. Verifier: C ABI function (n, task ids, token matrix, lengths) -> rewards/flags, multithreaded, unit-tested.
4. Generator: seeded, tiered, with a locked held-out set and a second untouched one.
5. Sampler: plain temperature/top-p, or a masked one if the grammar is closed.
6. Limits: max prompt tokens, max new tokens, KV size for max batch.
7. Parity test: engine logits vs the PyTorch INT8-simulated forward must match (we required >= 98% token agreement over 64 greedy steps before trusting RL).

