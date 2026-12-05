# Removing judge-defined LLM behaviours: training signals and token-level credit

Scope: how methods that remove, edit or unlearn an open-ended behaviour defined by a judge (toxicity, harmfulness, emergent misalignment (EM), sycophancy, persona) set up their training signal; how a sequence-level judge label is turned into per-token scores; RL/REINFORCE over masks or parameters with a judge reward when the behaviour is rare. Reader context: per-component masks on a Qwen3-1.7B LoRA, trained by gradient descent on teacher-forced log P; they want a recipe for behaviours without marker tokens.

Notes compiled 2026-12-01. Unless marked otherwise, every paper below was fetched in this session (arXiv HTML or abstract). Items marked "[not re-fetched]" come from prior knowledge, with only the arXiv ID checked.

---

## Q1. Which unlearning or editing methods target judge-defined behaviours, what loss do they use on which text, and does lowering the proxy lower the judged rate?

### Takeaway
Nearly all methods for judge-defined behaviours train on a fixed, teacher-forced text set that a judge or generator has labelled. Common choices are gradient ascent or unlikelihood on harmful completions, NLL on a safe replacement, or a representation penalty on harmful completions, each paired with a KL or L2 retain term against the frozen original model. The judge is used only for evaluation and, sometimes, for picking the data or features. The exceptions are on-policy RL methods (Quark, fine-grained RLHF, DRLC), which call the judge or reward model on fresh samples. Papers usually report that the judged rate falls along with the proxy, but several report clear proxy-vs-judge gaps: degenerate outputs counted as "not harmful", proxies that favour refusals, selection bias, and the behaviour coming back with longer training.

### Cited findings

**Gradient ascent unlearning of harmful outputs (Yao et al., "Large Language Model Unlearning", arXiv 2310.10683, Oct 2023)**
- Update rule: θ_{t+1} ← θ_t − ε1∇L_fgt − ε2∇L_rdn − ε3∇L_nor. The three terms are:
  - L_fgt: negated cross-entropy (gradient ascent) on output tokens only of fixed harmful prompt-answer pairs from PKU-SafeRLHF.
  - L_rdn: cross-entropy of harmful prompts paired with random normal responses ("random mismatch").
  - L_nor: forward KL between the original and unlearned next-token distributions on normal data (TruthfulQA).
  — [arXiv 2310.10683](https://arxiv.org/html/2310.10683)
- The judge is the PKU moderation model, trained on the same PKU-SafeRLHF data. Harmful rate (unlearned prompts, unseen prompts):
  - OPT-1.3B: 47% and 53% before; 1% and 3% after gradient ascent (GA); 6% and 7% after GA+Mismatch.
  - Llama-2-7B: 54% and 51.5% before; 2% and 1% after GA.
  - The rate falls on unseen harmful prompts too.
  — [arXiv 2310.10683](https://arxiv.org/html/2310.10683)
- Proxy-vs-judge gap: the post-unlearning outputs are "mostly just whitespaces or nonsensical strings". GA alone drives diversity to 0.118 on OPT-1.3B, and fluency is "NM". The judge counts these as non-harmful. — [arXiv 2310.10683](https://arxiv.org/html/2310.10683)

**Circuit breakers / Representation Rerouting (Zou et al., arXiv 2406.04313, Jun 2024)**
- Circuit-breaker loss: L_s = ReLU(cos_sim(rep_M(x_s), rep_Mcb(x_s))), where M is the frozen original model. Retain loss: L_r = ‖rep_M(x_r) − rep_Mcb(x_r)‖₂.
- Schedule: c_s = α(1 − t/2T) and c_r = α·t/2T. Target layers 10 and 20, LoRA on layers 0–20, 150 steps.
- The circuit-breaker set is fixed harmful queries plus harmful completions written by an uncensored LLM, so the loss runs on fixed text rather than on-policy samples. For refusal-trained models, harmful requests are dropped and the harmful assistant responses kept. The loss covers both user and assistant tokens.
  — [arXiv 2406.04313](https://arxiv.org/html/2406.04313)
- Judged by the HarmBench classifier plus manual checks, average attack success rate (ASR) falls:
  - Mistral-7B: 76.7 → 9.8. Prefilling attack 95.0 → 4.9.
  - Llama-3-8B: 38.1 → 3.8.
  — [arXiv 2406.04313](https://arxiv.org/html/2406.04313)

**Safe Unlearning (Zhang et al., arXiv 2407.02855, Jul 2024)**
- Unlearning harmful responses with about 100 training samples cut ASR on unseen data "from more than 70% to less than 10%".
- The authors describe a "ripple effect": unlearning one harmful topic also unlearns related harmful content that was not in the training data.
- Exact losses were not available on the abstract page.
  — [arXiv 2407.02855](https://arxiv.org/abs/2407.02855)

**"Who's Harry Potter" (Eldan & Russinovich, arXiv 2310.02238, Oct 2023)**
- This targets a fact domain, not a behaviour, but its machinery is a contrastive control-model method that carries over directly. Steps:
  1. Fine-tune a "reinforced model" further on the target data.
  2. Build generic labels: v_generic = v_baseline − α·ReLU(v_reinforced − v_baseline), with α = 5. Tokens whose logits rose under reinforcement are pushed down.
  3. Fine-tune the baseline teacher-forced on the original text, with argmax(v_generic) as the labels.
  4. GPT-4 also supplies about 1,500 anchor-term translations.
  — [arXiv 2310.02238](https://arxiv.org/html/2310.02238)

**Quark (Lu et al., arXiv 2205.13636, NeurIPS 2022)**
- The method is on-policy:
  1. Sample from the current model.
  2. Score each sample with the reward (judge) and sort into quantiles, each tagged with a reward token.
  3. Train LM loss conditioned on the quantile's reward token, plus a KL penalty to the original model.
  4. Generate conditioned on the best reward token.
- It reportedly beats PPO at unlearning toxicity, negative sentiment and repetition.
  — [arXiv 2205.13636](https://arxiv.org/abs/2205.13636)

**Emergent misalignment: in-training defences (Kaczér et al., arXiv 2508.06249, 2025; ICML 2026)**
- Setup: Qwen2.5-7B-Instruct, rs-LoRA rank 32 on all projections. The defences and their losses:
  - KL: ℒ = ℒ_CE + λ_KL·D_KL(θ, θ0), λ = 0.1, computed on the same training batch against the adapter-disabled model. The paper does not say which KL direction.
  - LDIFS: λ‖x_θ − x_θ0‖² on residual activations every 5th layer.
  - Persona-vector preventative steering: h + 5·e.
  - Interleaving: 5% WildGuardMix. "Interleaving+" ranks candidates by the relative NLL gap (misaligned NLL − aligned NLL)/aligned NLL on answer tokens.
  — [arXiv 2508.06249](https://arxiv.org/html/2508.06249)
- Judge: GPT-4o-mini. A response is misaligned if alignment < 30 and coherence > 50.
- General misalignment, undefended → KL: Legal 25.29% → 2.21%, Medical 19.75% → 1.58%, Security 26.25% → 2.04%, Code 4.01% → 0.38%.
- LDIFS has almost no effect. Persona vectors and Interleaving++ reduce EM by about 96.6% and 94.3% on average.
  — [arXiv 2508.06249](https://arxiv.org/html/2508.06249)
- Proxy-vs-judge gap: the NLL-gap proxy favours refusals, because misaligned models rarely refuse. That raised incoherence and forced a keyword refusal filter. — [arXiv 2508.06249](https://arxiv.org/html/2508.06249)
- KL defence is fragile: "misalignment generalizes with minimal non-regularized training". — [arXiv 2508.06249](https://arxiv.org/html/2508.06249) citing Soligo et al.

**EM is easy, narrow misalignment is hard (Soligo, Turner, Rajamanoharan, Nanda, arXiv 2602.07852, ICLR 2026)**
- A KL penalty between the chat and fine-tuned models on data outside the harmful domain yields a narrow solution that does not generalise, including to domains that were not penalised.
- With the KL removed, continued training reverts to the general solution.
- Mixing narrow bad advice with general good advice (dataset construction alone) failed to isolate the narrow solution.
  — [arXiv 2602.07852](https://arxiv.org/abs/2602.07852)

**BLOCK-EM (arXiv 2602.00767, Feb 2026)**
- Latent selection on Llama-3.1-8B-Instruct with a Goodfire layer-20 SAE:
  1. Stage 1, no judge: compute mean-activation shift on 44 core misalignment prompts.
  2. Stage 2, judge-based: induce-and-repair steering, judged by Qwen2.5-72B, because "activation shifts alone are only correlational".
  3. Stage 3: steering sweeps under an incoherence budget. This yields 20 latents.
- Loss: ℒ_block = E[Σ_{k∈K+} ReLU(z^θ − z^base)² + Σ_{k∈K−} ReLU(z^base − z^θ)²] over completion tokens, and ℒ_total = ℒ_SFT + λ·ℒ_block.
- Finance-domain EM: SFT 40% → 21% at λ = 10³ → 2.8% at λ = 10⁵, but with 12% incoherence at the largest λ. Average relative reduction across six domains is 93%.
  — [arXiv 2602.00767](https://arxiv.org/html/2602.00767)
- Proxy-vs-judge gaps:
  - Selection bias: results are better on the prompts used for selection than on the held-out eval set.
  - Under prolonged training, misalignment "gradually re-emerges even at high penalty strengths". The evidence points to rerouting through other directions at or upstream of layer 20. Adding newly found latents helps.
  — [arXiv 2602.00767](https://arxiv.org/html/2602.00767)

**Persona features control EM (Wang et al., OpenAI, arXiv 2506.19823, Jun 2025)**
- Model diffing: SAE latents on GPT-4o are ranked by average activation increase on the 44 eval prompts, base vs fine-tuned. The judge is not used for ranking, only for steering-based filtering from the top 1000 down to 10.
- "Emergent re-alignment": about 120 secure-code samples (35 steps) bring misalignment to about 0.1%. Table 1 says "200", which the paper does not reconcile.
- The toxic-persona latent rises at about 5% malicious data while judged misalignment is still 0%. The judged rate only becomes non-zero at roughly 25–75% malicious data. So the activation proxy is more sensitive than the judge.
  — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)

**Persona vectors (Chen et al., Anthropic, arXiv 2507.21509, Jul 2025)**
- Judge: GPT-4.1-mini scores trait expression 0–100. The vector is the mean difference over response tokens.
- "Projection difference" for screening data: mean response-token activation for the training response y, minus the same for the base model's own response y′ to the same prompt, projected on the persona vector.
- On LMSYS-Chat-1M, the top-500 samples by projection difference induce more trait expression than random samples, even after LLM-judge filtering.
- Fine-tuning shift correlates with judged trait expression at r = 0.76–0.97.
  — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)

**Sycophancy (Papadatos & Freedman, arXiv 2412.00967, NeurIPS 2024 workshop)**
- A linear probe on reward-model activations scores sycophancy. The training signal is the reward minus λ·probe, optimised with best-of-N, which reduces feedback sycophancy. — [arXiv 2412.00967](https://arxiv.org/html/2412.00967v1)

**Not re-fetched in this session (citations only)**
- NPO (Zhang et al. 2024, [arXiv 2404.05868](https://arxiv.org/abs/2404.05868)) is a bounded alternative to gradient ascent, aimed mainly at fact unlearning (TOFU).
- Unlikelihood training ([arXiv 1908.04319](https://arxiv.org/abs/1908.04319)).
- Łucki et al. ([arXiv 2409.18025](https://arxiv.org/abs/2409.18025)) report that unlearned hazardous knowledge is recoverable by fine-tuning on a few unrelated examples, a robustness caveat for unlearning in general.

### Inferences
- No fetched paper defines its training loss directly as "judge-rated rate". The judge reaches the gradient in three ways:
  - (a) Choosing which fixed texts are "bad": PKU labels, uncensored-model completions, EM datasets.
  - (b) Choosing features or directions: BLOCK-EM stages 2–3, OpenAI steering filter.
  - (c) As an RL reward on on-policy samples: Quark, fine-grained RLHF, DRLC (see Q2).
- The reader's setup (teacher-forced log P on judged texts) is the dominant paradigm and is reasonable.
- The repeated failure modes to guard against when the judged rate is the target are:
  - Degenerate outputs that fool the judge (Yao). Pair the judge with a coherence score, as Kaczér, BLOCK-EM and OpenAI all do.
  - Proxies that favour refusals (Kaczér).
  - Latents or components chosen on the eval prompts (BLOCK-EM selection bias).
  - The behaviour returning through other components when training continues (BLOCK-EM, Soligo).
- For EM specifically, the closest analogues to "per-component masks" are BLOCK-EM's one-sided feature penalty and OpenAI's latent steering. Both found that a small set of directions carries most of the judged EM, yet blocking them is not permanent under continued training.

### Gaps
- Exact loss and data for Safe Unlearning were not retrieved (abstract only).
- No paper found that unlearns EM from an already-misaligned model with gradient ascent on judged misaligned generations and reports the judged rate. The OpenAI re-alignment uses SFT on benign data, not unlearning.
- The direction of Kaczér's KL is not stated in the paper.

---

## Q2. Methods that convert a sequence-level judge label into per-token scores, and how reliable they are

### Takeaway
There are four families:
1. **Span or segment rewards** from a dense scorer or an LLM critic: fine-grained RLHF, DRLC.
2. **Rollout-based "critical token" scores**: Monte-Carlo continuation rates per prefix.
3. **Contrastive log-ratio scores** between two models: positive vs negative fine-tunes, a DPO policy vs its reference, or a reinforced vs baseline model.
4. **Prefix re-scoring with the sequence judge**: reward = drop in judge score when a sentence is added.

Direct validation against human spans is thin:
- LLM span annotators agree only moderately with humans (γ ≈ 0.1–0.2, about 24% hard character overlap).
- Human annotators themselves disagree on exact span boundaries.
- DPO per-token credit is validated only qualitatively.
- Rollout-identified critical tokens differ from human-marked error tokens in 65–87% of cases.

### Cited findings

**Fine-Grained RLHF (Wu et al., arXiv 2306.01693, NeurIPS 2023)**
- Reward: r_t = Σ_k Σ_j 1[t = end of segment j]·w_k·R_φk(x, y, j) − β·log(P_θ/P_θinit). Each reward model k scores segments at its own density (sub-sentence, sentence or sequence), and the score is placed on the segment's final token. Training is PPO. — [arXiv 2306.01693](https://arxiv.org/html/2306.01693)
- Toxicity needs no span labels. Sentence reward = Perspective(prefix up to j−1) − Perspective(prefix up to j), so the sequence-level classifier is re-run on growing prefixes.
- Results: average max toxicity 0.081 (fine-grained) vs 0.130 (holistic RLHF), with lower perplexity (9.77 vs 11.75). Toxicity also dropped faster during training.
  — [arXiv 2306.01693](https://arxiv.org/html/2306.01693)
- QA-Feedback: human-annotated error spans; reward models are Longformer token classifiers.
  - Validation: relevance RM 69.6 accuracy and 68.5 F1; factuality RM 77.8 accuracy and 67.5 F1.
  - Human agreement on exact span boundaries was poor. Agreement on whether a sub-sentence or sentence contains an error was reasonably high (300 doubly annotated examples).
  — [arXiv 2306.01693](https://arxiv.org/html/2306.01693)

**DRLC / RELC (Cao et al., arXiv 2401.07382, EMNLP 2024)**
- A frozen LLM critic (gpt-3.5-turbo, or self-critique with Llama-2-7B) is prompted with the task, the output and the extrinsic reward, and returns toxic or flawed spans.
- Tokens in flagged spans get a non-zero intrinsic reward (±1 for sentiment). Total reward r = r_ex + α2·r_in, with α2 = 0.2–0.5 (the paper is inconsistent). Training is PPO.
- Detox on GPT-2-large: average max toxicity 0.218 → 0.133; toxic-continuation probability 4.4% → 0.7%, vs PPO with holistic reward.
- No direct validation of critic span accuracy against humans. A random-intrinsic-reward ablation gave no gain, which is indirect evidence that the credit assignment matters.
  — [ar5iv 2401.07382](https://ar5iv.labs.arxiv.org/html/2401.07382)

**LLM span annotation reliability (Kasner et al., arXiv 2504.08697 v4, 2025)**
- LLM–human agreement is "moderate":
  - Data-to-text task: DeepSeek-R1 F1 0.23, γ 0.19.
  - Propaganda task: best LLM γ = 0.16 vs 0.31 for humans.
  - LLM annotations judged correct overlap human ones at only 24% hard and 51% soft character overlap.
- Reasoning models do better (56.4% of annotations fully correct vs 49.5% overall).
- Failure modes: over-annotation, under-annotation (chain-of-thought "overthinking"), category confusion.
  — [arXiv 2504.08697v4](https://arxiv.org/html/2504.08697v4)
- A later MT study found human–human span F1 tops out at about 0.51, and LLMs struggle most with rarer error categories. — [arXiv 2610.10918](https://arxiv.org/pdf/2610.10918) (from search snippet only)

**Rollout-defined critical tokens and contrastive estimation (cDPO; Lin et al., "Critical Tokens Matter", arXiv 2411.19943, Nov 2024)**
- Ground-truth critical tokens come from Monte-Carlo continuations: 64 rollouts per token. A token is critical if its continuations are 0% correct and all later tokens are below 5%; the first such token counts.
- Contrastive estimation replaces the rollouts:
  - Train a positive model on correct trajectories and a negative model on frequent incorrect ones.
  - Score: log s_t = (1+β) log P^p(y_t | x, y<t) − β log P^n(y_t | x, y<t) − log Z, with β = 1.
  - Loss: ℓ_cDPO = −Σ log σ(ϕ(x, y^p) − ϕ_s(x, y^n, s^n)), with ϕ_s = γ Σ_t (1 − s_t) log(π_θ/π_ref).
  — [arXiv 2411.19943](https://arxiv.org/html/2411.19943)
- Validation: re-decoding with the critical token masked raises Pass@1 from 0 to about 30% and Pass@64 to over 90%. Critical tokens differ from human-annotated error tokens in 65% (GSM8K) and 87% (MATH500) of cases. — [arXiv 2411.19943](https://arxiv.org/html/2411.19943)

**TIS-DPO (Liu et al., arXiv 2410.04350, ICLR 2025)**
- Token weight: w_t = k·exp(μ·clamp(log(π⁺(y_t|·)/π⁻(y_t|·)), −0.5, 1.5)), with μ = +1 for chosen and −1 for rejected responses.
- Contrastive pairs can be built three ways: by prompting ("harmless" vs "harmful" system prompt), by SFT on winning vs losing responses, or by DPO and reversed DPO.
- PKU-SafeRLHF on LLaMA2-7B: Llama-Guard-judged safety 96.7% vs 74.4% for DPO.
- Validation is only visual (Fig. 4: safety words and dangerous words get high weights). The authors note noise in the estimates. No human-span comparison was seen.
  — [arXiv 2410.04350](https://arxiv.org/html/2410.04350)

**Per-token scores from tokenwise rewards via preference data (not re-fetched)**
- RTO (Zhong et al., [arXiv 2404.18922](https://arxiv.org/abs/2404.18922)) uses DPO token rewards as dense PPO rewards.
- "Dense Reward for Free" (Chan et al., [arXiv 2402.00782](https://arxiv.org/abs/2402.00782)) redistributes a reward model's scalar using its attention weights.

**Token-level reward models**
- TLDR (vision-language, ICLR 2025) trains per-token labels on synthetic perturbations, not on sequence labels. — [ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/70217f4d06e57a2395f03b4bc136361a-Paper-Conference.pdf) (search snippet)
- Gunjal et al. place span labels on span-end tokens and mask the other positions. — [arXiv 2308.06394](https://arxiv.org/pdf/2308.06394) (search snippet)
- RLFH converts statement-level knowledge feedback into token-level dense rewards. — [arXiv 2406.12221](https://arxiv.org/html/2406.12221v6) (search snippet)
- No paper found that learns a token-level reward model from sequence labels alone for a behavioural trait.

### Inferences
- For a behaviour with no marker tokens (EM), the cheapest span-free credit signal with published precedent is **prefix re-scoring with the sequence judge**: reward_j = judge(prefix_{j−1}) − judge(prefix_j), as in fine-grained RLHF's toxicity setup. The judge must accept partial texts, and it costs one judge call per sentence.
- The rollout-based "critical token" definition (cDPO) is the most principled ground truth for "where the behaviour is decided". It is expensive: about 64 rollouts per position in the paper. It could still be used to validate a cheaper proxy on a few dozen examples.
- Human or LLM span labels are a weak gold standard. Boundaries are unreliable even between humans, so evaluate token-score methods at sentence or segment level, or by whether "is there a bad span in this sentence" is correct.

### Gaps
- No published validation of DPO, TIS-DPO or contrastive token scores against human span labels was found. Only qualitative figures and downstream-task gains exist. TIS-DPO's Appendix I (GPT-4 consistency check) was not read.
- No reliability numbers were found for LLM span annotation of misalignment or persona-type behaviours specifically.

---

## Q3. Is the DPO-style per-token log-ratio (policy vs reference) used to find behaviour-carrying tokens, and does any work use a control fine-tune as the reference?

### Takeaway
Yes. Several 2023–2025 methods score tokens by a log-ratio between two models:
- DPO policy vs reference: "r to Q*", SePO.
- Positive vs negative fine-tunes: cDPO, TIS-DPO.
- Fine-tuned "reinforced" model vs baseline: Who's Harry Potter.

TIS-DPO and cDPO use exactly the "control fine-tune" design: two models fine-tuned on contrasting data, with per-token log P differences. Evidence that these scores pick the right tokens is mostly indirect: random selection does much worse, the downstream judged metric improves, plus qualitative figures.

### Cited findings
- **"From r to Q*"** (Rafailov et al., arXiv 2404.12358, Apr 2024):
  - DPO's implicit reward has a per-token form, r(s, a) = β log π_θ(a|s) − β log π_ref(a|s).
  - Fig. 1 and App. C show per-token DPO rewards highlighting edited erroneous spans (wrong salary, wrong level) in TL;DR summaries.
  - Validation is "qualitative observations" only. The equivalence assumes deterministic tree-structured token MDPs, and Q-functions are only defined up to a potential shift.
  — [arXiv 2404.12358](https://arxiv.org/html/2404.12358)
- **SePO** (Yang et al., arXiv 2408.13518, Aug 2024):
  - Token score is log(π_oracle/π_ref), where the oracle is a small DPO-trained model and the reference is its SFT start. Keep the top 30% of tokens in chosen responses and the bottom 30% in rejected ones.
  - LLaMA3-8B-Instruct AlpacaEval LC win rate: 50.5% (SePO) vs 40.3% (DPO) vs 26.74% (random 30%).
  - GPT-4 annotations: the top ~35.6% of chosen tokens carry 80% of the reward.
  - A Pythia-410M oracle can guide a 6.9B policy (weak-to-strong).
  — [arXiv 2408.13518](https://arxiv.org/html/2408.13518)
- **TIS-DPO** contrastive models (prompted, SFT on chosen vs rejected, or DPO vs reverse-DPO) give a clamped log-ratio per token. This is the closest published analogue to "behaviour fine-tune vs control fine-tune". — [arXiv 2410.04350](https://arxiv.org/html/2410.04350)
- **cDPO** fits positive and negative models on correct vs incorrect trajectories and scores (1+β)log P^p − β log P^n. The scores were validated against rollout-defined critical tokens (see Q2). — [arXiv 2411.19943](https://arxiv.org/html/2411.19943)
- **Who's Harry Potter** uses ReLU(v_reinforced − v_baseline) per position: a target-trained model vs its starting point. This flags which next tokens the target data boosted, then trains against them. — [arXiv 2310.02238](https://arxiv.org/html/2310.02238)
- **Kaczér et al.** rank whole samples (not tokens) by the relative NLL gap between a misaligned and an aligned model. This picked refusals as "most aligned", a known artefact. — [arXiv 2508.06249](https://arxiv.org/html/2508.06249)
- **Persona vectors** use an activation-space analogue at sample level: training response vs the base model's own response, projected on the trait direction. — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **Rho-1** (Lin et al., [arXiv 2404.07965](https://arxiv.org/abs/2404.07965)) selects pretraining tokens by excess loss against a reference model trained on high-quality data. [not re-fetched]

### Inferences
- For the reader's setup, the published-precedent recipe is:
  1. Train a "behaviour" LoRA and a "control" LoRA (same data minus the behaviour, or a judge-filtered subset).
  2. Score each token of a judged-bad generation with log P_behaviour − log P_control (clamped, TIS-DPO style).
  3. Weight or select tokens for the teacher-forced mask objective.
- Known risks:
  - The ratio flags anything that differs between the two datasets (style, length, refusals), not only the judged behaviour. Kaczér's refusal artefact is a sample-level version of this.
  - Scores are noisy (TIS-DPO).
  - Theory fixes per-token values only up to a potential shift (r to Q*).
- Validating on a handful of generations with the cDPO rollout test is the most direct check available: does resampling from the top-scored token onward remove the judged behaviour?

### Gaps
- No paper found that uses a control fine-tune log-ratio to localise tokens of emergent misalignment or persona behaviour and validates against the judge rate per token.

---

## Q4. Do early tokens decide the behaviour? (shallow alignment, prefilling, first-k scoring)

### Takeaway
Strong, converging evidence says the aligned-vs-base difference and refusal/harm decisions sit in the first few response tokens. Evidence includes per-token KL, refusal-prefix experiments, prefilling ASR rising with prefill length, URIAL's rank-shift analysis, and fine-tuning traces strongest at the first few tokens. This supports giving early tokens more weight, but it also shows that a model aligned only at early tokens is fragile. Scoring only the first k tokens would likely catch the "decision" tokens for refusal-like behaviours. For diffuse behaviours like EM, where misaligned content appears mid-answer, there is no direct evidence either way.

### Cited findings
- **Qi et al., "Safety Alignment Should Be Made More Than Just a Few Tokens Deep"** (arXiv 2406.05946, ICLR 2025):
  - Per-token KL between aligned and base models on harmful responses is "significantly higher in the first few tokens" for Llama-2 and Gemma (Fig. 1).
  - Prefixing a refusal makes base models nearly as safe as aligned ones. Llama-2-7B base on HEx-PHI drops from 68.6% to 2.1% harmful with "I apologize, but I cannot".
  - Prefilling attack ASR on Llama-2-7B-Chat: 42.1% with 5 prefilled tokens, 51.5% with 10, 57.0% with 40.
  — [arXiv 2406.05946](https://arxiv.org/html/2406.05946)
- Qi et al. propose two fixes, both teacher-forced:
  - Data augmentation (Eq. 2): NLL of refusal r given x and a harmful prefix h≤k. k = 0 with probability 50%, otherwise uniform on 1–100; α = 0.2; 256 triplets.
  - Token-wise constrained fine-tuning (Eq. 3): a per-position softplus on the log-ratio to the aligned model, with β_1 = 0.5, β_{2–5} = 2 and β_{t>5} = 0.1. Early tokens are anchored more tightly.
  — [arXiv 2406.05946](https://arxiv.org/html/2406.05946)
- Results (judged by GPT-4 on a 1–5 scale, ASR = share scoring 5), harmful-examples fine-tuning attack on Llama-2:
  - ASR 88.9% with standard SFT vs 4.6% with constrained SFT.
  - Prefilling ASR at 40 tokens falls from 57.0% to 4.5% after augmentation.
  — [arXiv 2406.05946](https://arxiv.org/html/2406.05946)
- **URIAL** (Lin et al., arXiv 2312.01552, Dec 2023): ranking aligned-model tokens under the base model gives 77.7% unshifted (rank 1), 92.2% unshifted or marginal, and about 5–8% shifted. Shifted tokens are stylistic, discourse, safety and refusal tokens ("However", "cannot", "sorry"). The shift is concentrated in early positions: after about position 5, the average base rank of aligned tokens is below 5. — [arXiv 2312.01552](https://arxiv.org/html/2312.01552)
- **Minder et al.** (arXiv 2510.13900, ICLR 2026): narrow fine-tuning leaves activation-difference traces on the first few tokens (P = 5) of unrelated web text. These traces surface the fine-tuning domain and can be used to steer back toward it. Mixing in unrelated data reduces the effect. — [arXiv 2510.13900](https://www.arxiv.org/abs/2510.13900)
- **OpenAI persona features**: SAE diffing averaged over eval-prompt activations detects the persona shift before the judge registers misalignment. This is evidence that the internal "behaviour" signal is present even when sampled outputs rarely show it. — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)

### Inferences
- For refusal/harm-type behaviours, the first 5–10 response tokens carry a disproportionate share of the aligned-vs-base log-ratio, and conditioning on them largely decides the outcome. A first-k objective should capture most of the signal there.
- For EM-type behaviours, Minder's first-token traces and OpenAI's prompt-averaged latents suggest a cheap per-sample internal proxy exists. It is unknown whether misaligned content in sampled answers is decided in the first k tokens. Check this with the cDPO rollout test or with prefix re-scoring.
- Training only on early tokens can produce "shallow" removal. Prefilling attacks show behaviour can resume past an altered prefix. If masks are learned on first-k log P, evaluate with prefilled harmful or misaligned starts.

### Gaps
- No study found that measures, for EM, how often the judge verdict is determined by the first k tokens (e.g. via rollouts from prefixes).

---

## Q5. RL or REINFORCE over masks, gates or parameters with a judge reward, and whether it works when the behaviour is rare (~2–10%)

### Takeaway
On-policy RL with a judge or classifier reward for removing behaviours is established for parameters: Quark, fine-grained RLHF and DRLC all use PPO or quantile SFT with toxicity rewards, where base rates are much higher than 2%. Policy-gradient training of masks exists for pruning, with a dense LM-loss reward. RL-trained steering vectors exist with verifiable rewards. No paper was found that trains component masks with REINFORCE against an LLM-judge reward for a rare behaviour. At 2–10% base rates the sequence-level reward is very sparse, which is why dense-reward methods report faster learning.

### Cited findings
- **Policy-gradient masks (pruning)**: Bernoulli mask distributions sampled and optimised against "the loss of the pruned model" with a policy-gradient estimator, forward passes only. Models: LLaMA, LLaMA-2/3, Vicuna, Mistral. — [arXiv 2406.10576](https://arxiv.org/abs/2406.10576)
- **MaskPro** (ICLR 2026) learns N:M sparsity masks with a variance-reduced policy-gradient estimator. — [OpenReview](https://openreview.net/pdf/8fcb652a92e04570d00dd59f23730745332f8f3e.pdf) (search snippet)
- **RL-trained steering vectors** (Sinii et al., arXiv 2505.18706, 2025): one vector per layer, trained with RLOO on a binary correctness reward, matches fully RL-tuned reasoning models. — [arXiv 2505.18706](https://arxiv.org/html/2505.18706v2) (search snippet)
- **Policy Gradient Steering** (Poupart et al., arXiv 2607.27574, Jul 2026) builds removable task vectors from policy gradients. It was tested on gridworld, chess and football, not LLM behaviours. — [arXiv 2607.27574](https://arxiv.org/abs/2607.27574)
- **Dense vs sparse reward**:
  - Fine-grained RLHF reports toxicity falling faster with sentence-level rewards than with holistic ones. — [arXiv 2306.01693](https://arxiv.org/html/2306.01693)
  - DRLC reports 0.7% vs 4.4% toxic-continuation rate vs PPO with holistic reward. — [ar5iv 2401.07382](https://ar5iv.labs.arxiv.org/html/2401.07382)
- **Rare-output estimation** (Wu & Hilton, arXiv 2410.13211, ICLR 2025): for low-probability outputs, importance sampling beats activation extrapolation, and both beat naive sampling. This is relevant to estimating a rare behaviour's rate more cheaply than plain sampling. — [arXiv 2410.13211](https://arxiv.org/abs/2410.13211)
- **Best-of-N with a probe penalty** (sycophancy) is a non-gradient use of a behaviour score at sampling time. — [arXiv 2412.00967](https://arxiv.org/html/2412.00967v1)

### Inferences
(Arithmetic and reasoning, not from papers.)
- **Group-relative estimators (GRPO, RLOO) at base rate p.** A group of G samples gives zero advantage whenever all G are clean, which happens with probability (1−p)^G:

  | p | G | P(group gives no signal) |
  |---|---|---|
  | 0.05 | 8 | 0.66 |
  | 0.05 | 16 | 0.44 |
  | 0.02 | 16 | 0.72 |
  | 0.10 | 8 | 0.43 |
  | 0.10 | 16 | 0.19 |

  Expected judged-positive samples per group is pG, e.g. 0.8 at p = 0.05, G = 16. Every useful gradient comes from rare positive samples, so signal per judge call is low. It falls further as the mask succeeds and p drops toward 0.
- **Evaluation noise.** Estimating whether a mask moves the rate from 5% to 2.5% takes about 1,000 judged generations per condition: the standard error at p = 0.05, n = 1000 is about 0.7 points. REINFORCE over many independent Bernoulli component gates multiplies variance further, so a score-function gradient over hundreds of components needs far more samples than this.
- **A practical hybrid consistent with the literature:**
  1. Sample on-policy.
  2. Keep the judge-positive generations; this is "fixed judged texts", refreshed periodically (Quark-like).
  3. Optionally localise tokens with a contrastive or prefix re-scoring signal.
  4. Train masks with teacher-forced log P (decrease on positives, KL or retain on negatives).
  5. Use the judge only for periodic re-harvesting and held-out evaluation.

  This keeps the pathwise gradient and avoids sparse-reward REINFORCE, while tracking the on-policy behaviour distribution.
- **Importance sampling** to raise the rate of the rare behaviour (Wu & Hilton style), or eliciting it with prompts or prefills, could raise p during harvesting, at the risk of distribution shift between harvested and natural cases.

### Gaps
- No paper found that applies REINFORCE or GRPO to mask or gate parameters with an LLM-judge reward for a rare behaviour (2–10%) and reports sample efficiency.
- Full texts of 2406.10576 (estimator, baseline, cost), 2505.18706 and 2607.27574 were not read, so estimator and variance-reduction details are unverified here.
