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
- Budget: file <= ~9 MB so it sits in L2 beside KV cache with room for many parallel sequences.

Looping blocks because parameter count is the L2 constraint, compute is not. Same shape for every specialist means hot-swap is a 10-107 ms load of a new 8 MB blob.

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

Common backbone: the engine that generates is the engine that ships. A standalone SYCL/ESIMD program keeps INT8 weights pinned in L2, samples thousands of rollouts in parallel (counter-based Philox RNG, no Python in the loop), a CPU verifier scores them, the learner updates. 47x faster than PyTorch XPU on identical rollouts. That speed is why RL is practical at 8M params: ~8k rollouts per generation, hundreds of generations per hour.

Three RL styles were used. Pick by how structured the reward is.

A. LOO-ROLL evolution strategy.
- P=1024 perturbed copies, B=8 fresh instances each. Perturbations are low-rank (rank 1, burst to 4), generated on the fly from a stateless RNG, so no P copies of the weights exist and the shared base GEMM stays in L2.
- Fitness = mean verifier reward. Leave-one-out baseline, normalized advantage, momentum SGD on FP32 shadow weights, requantize to INT8 each step, noise cosine-annealed.
- Pros: no backprop, acts directly on the quantized deployed model, trivially parallel. Cons: slow, small gains once SFT is strong.
- Safety: snapshot every 25 gens; roll back and halve step size if a hard health metric drops; curriculum bumps tier when rolling exact rate passes 0.65.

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
- Graded by zero-shot generalization to held-out instances never seen in training (Spearman rho of predicted vs measured, top-1 and best-of-4 speedup over stock). Curve in b70_superopt/runs/vllm_2026_all64/live_report.md: rho 0.48 -> ~0.74, best-of-4 ~3.0-3.3x geomean on held-out shapes.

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

