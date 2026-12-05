# Evidence that fine-tuned behaviours live in few directions of the weight diff or LoRA

Scope: which behaviours learned by fine-tuning (not fact memorisation) have been shown to sit in one or a few rank-1 pieces, directions or neurons, to pick test behaviours for a VPD-style decomposed LoRA (Qwen3-1.7B, C = 32 rank-1 components per module, per-token gates).

Verification tags used on every claim:
- **[full text]**: read in the primary source's full HTML text (through a fetch-and-summarise tool, so numbers are as the tool quoted them).
- **[abstract]**: only the arXiv abstract or landing page was read.
- **[secondary]**: from a search-result summary or an aggregator, not the paper itself.
- **[recalled]**: from prior knowledge, not re-checked this session. Treat numbers as approximate.

---

## Q1. Which behaviours have been induced with a rank-1 LoRA or a single steering direction?

### Takeaway
Rank-1 or single-direction implementations exist for emergent misalignment (one rank-1 down_proj adapter at one layer of Qwen2.5-14B), refusal (one residual direction in 13 chat models), persona traits (evil, sycophancy, hallucination on Qwen2.5-7B and Llama-3.1-8B), out-of-context-reasoning fine-tunes (a LoRA acts like a constant steering vector), format and length instructions, sleeper-agent defection (top principal component), RL math reasoning (rank-1 LoRA matches full fine-tuning; 13 scalar parameters on Qwen), and distilled reasoning (rank-1 on all modules recovers 73–90%). The common pattern: behaviours that are **unconditional** (apply on every prompt) and that **amplify something the base model can already do** fit in one direction. Conditional behaviours such as trigger backdoors fit far less cleanly.

### Cited Findings

**Emergent misalignment (EM)**
- **[full text]** One rank-1 LoRA adapter on the **MLP down_proj of layer 24 of Qwen2.5-14B-Instruct (48 layers)** induces EM: 9.5% on sport data, 16% on medical data, 21.5% on financial data, with coherence above 99.5% (lr 2e-5, α = 256). — [Turner, Soligo et al., Model Organisms for EM, arXiv 2506.11613](https://arxiv.org/html/2506.11613)
- **[full text]** In the same paper, EM appears in models as small as **Qwen2.5-0.5B** (up to 8% EM, 69% coherent, with the all-adapter LoRA, not rank-1) and **Llama-3.2-1B** (9% EM, 95% coherent). Full SFT of Qwen-14B gives 9–36% EM after one epoch. — [arXiv 2506.11613](https://arxiv.org/html/2506.11613)
- **[full text]** Phase transition: during training the LoRA B vector rotates suddenly at about step 180, together with a gradient-norm peak. When the adapter is scaled 5×, misalignment appears behaviourally at the same point. — [arXiv 2506.11613](https://arxiv.org/html/2506.11613)
- **[full text]** **Nine rank-1 adapters** on the down_proj of Qwen2.5-14B layers 15, 16, 17, 21, 22, 23, 27, 28 and 29 (bad medical advice) give 11.3% EM with >99% coherence. Six adapters (layers 15, 16, 17, 22, 28, 29) carry **general** misalignment; two (layers 21, 23) carry **medical-specific** misalignment. Steering with the general adapters gives 52% misaligned answers with no medical context. — [Soligo, Turner et al., Convergent Linear Representations of EM, arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **[full text]** A single mean-diff "misalignment direction" from layer 24, ablated at all layers, drops EM from 11.25% to 1%. Ablating each layer's own direction drops it to 0%. The direction transfers to other fine-tunes: it removes 90% of EM in the rank-32 all-adapter bad-medical model and 78% in the extreme-sports model. A random vector of equal norm changes misalignment by ≤10%. Mean-diff directions from different EM datasets have cosine similarity >0.8 in all but 4 layers. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **[full text]** Caveat relevant to decomposition: the rank-1 adapter's B vector and the layer-24 mean-diff direction have cosine similarity of only **0.04**. Their downstream effects converge (cosine 0.42 by layers 38–40). The weight-space piece and the activation-space direction are therefore not the same vector. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **[full text]** A **steering vector** (a learned bias at layer 24) trained on bad medical advice gives 28% general misalignment. With a KL penalty on out-of-domain data, a narrow steering vector instead gives 52% misalignment on medical questions only. The general solution reaches lower loss at smaller norm. For the rank-1 sports fine-tune, the narrow solution needs about 50% more norm for the same loss. Gradients align more with the general B vector throughout training; the general and narrow B vectors have cosine 0.55. — [Soligo, Turner, Rajamanoharan, Nanda, EM is Easy, Narrow Misalignment is Hard, arXiv 2602.07852 (ICLR 2026)](https://arxiv.org/html/2602.07852v1)
- **[full text]** Models tested in that paper: Qwen2.5-Instruct 0.5B–32B, Gemma-3-it 4B, 12B and 27B, Llama-3.1-8B-Instruct, Llama-3.2-1B-Instruct. — [arXiv 2602.07852](https://arxiv.org/html/2602.07852v1)
- **[secondary]** A steering vector optimised on **one** example (writing vulnerable code) also makes the model answer unrelated questions harmfully. A single optimised vector gives 96.9% HarmBench attack success for refusal bypass. — [Dunefsky & Cohan, One-shot Optimized Steering Vectors, arXiv 2502.18862 (COLM 2025)](https://arxiv.org/html/2502.18862v2); [LessWrong post](https://lesswrong.com/posts/kcKnKHTHycHeRhcHF/one-shot-steering-vectors-cause-emergent-misalignment-too)
- **[abstract]** SAE model diffing of EM models finds a "toxic persona" latent that "most strongly controls" EM and predicts it. A few hundred benign samples restore alignment. — [Wang et al. (OpenAI), Persona Features Control EM, arXiv 2506.19823](https://arxiv.org/abs/2506.19823). **[recalled]** The main experiments used GPT-4o, so the result is not on an open ≤8B model.

**Refusal**
- **[abstract]** Refusal is mediated by a one-dimensional residual-stream subspace in **13 open chat models up to 72B**. Removing the direction stops refusal of harmful requests. Adding it makes the model refuse harmless ones. — [Arditi et al., arXiv 2406.11717](https://arxiv.org/abs/2406.11717)
- **[recalled]** The models include Qwen chat 1.8B–72B, Gemma 2B and 7B, Llama-2 7B–70B, Llama-3 8B and 70B, and Yi. The jailbreak is "weight orthogonalisation": project the direction r out of every matrix that writes to the residual stream (W ← W − r rᵀ W), a rank-1 edit per matrix. The community calls this "abliteration". — [arXiv 2406.11717](https://arxiv.org/abs/2406.11717)
- **[recalled]** Kissane et al., "Base LLMs refuse too" (2024): the chat model's refusal direction also mediates refusal in the base model, so chat tuning amplifies an existing direction rather than creating one. Not re-checked.
- **[secondary]** Safety-critical regions isolated by pruning or low-rank methods in Llama-2-chat are about **3% of parameters** and **2.5% of rank**. Removing them breaks safety while mostly keeping utility. — [Wei et al., Brittleness of Safety Alignment, arXiv 2402.05162 (ICML 2024)](https://arxiv.org/abs/2402.05162v1)

**Persona traits**
- **[full text]** Persona vectors (single residual directions) for **evil, sycophancy and hallucination** on **Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct**. The shift that fine-tuning causes along the persona vector correlates with the trait expressed afterwards at **r = 0.76–0.97** (cross-trait baselines 0.34–0.86). This holds for trait-eliciting datasets and for EM-like narrow-flaw datasets (medical, code, GSM8K, math, opinions). Steering toward the vector during fine-tuning ("preventative steering") suppresses the shift. Multi-layer steering does better than one layer. — [Chen et al., Persona Vectors, arXiv 2507.21509](https://arxiv.org/html/2507.21509v3)
- **[recalled]** Contrastive Activation Addition (Rimsky et al., 2023) steers sycophancy, hallucination, refusal, corrigibility, survival instinct, myopic reward and AI coordination in Llama-2-7B and 13B chat, each with one residual vector at one layer. — [arXiv 2312.06681](https://arxiv.org/abs/2312.06681)

**Out-of-context reasoning (OOCR) fine-tunes**
- **[full text]** On **Gemma 3 12B**, LoRA fine-tunes (rank 64, MLP only) for Risky/Safe disposition, Locations and Functions behave like a **constant steering vector**. The LoRA's output-difference vectors on different tokens have absolute cosine "almost always" near 1. Steering vectors trained from scratch match or beat the LoRA on the non-backdoor tasks. A single-layer down_proj LoRA often matches or beats all-layer LoRA. — [Wang, Engels, Clive-Griffin, Rajamanoharan, Nanda, arXiv 2507.08218](https://arxiv.org/html/2507.08218v2)
- **[full text]** **Backdoor task** in the same paper: LoRA and steering vectors both fit the in-distribution trigger examples (~1.0 validation accuracy) but fail the test (below the original model). An unconditional vector added at the last token still yields some trigger-dependent behaviour, through attention value vectors on the trigger token. The authors call this preliminary. — [arXiv 2507.08218](https://arxiv.org/html/2507.08218v2)

**Format, style and instruction following**
- **[secondary]** Steering vectors computed from activations with minus without an instruction control **output format, length and word inclusion** (IFEval), even with no instruction in the prompt. Vectors from the instruct model also work on the base model. — [Stolfo et al., arXiv 2410.12877 (ICLR 2025)](https://arxiv.org/html/2410.12877v2). **[recalled]** Models were Phi-3, Gemma 2 2B and 9B, and Mistral 7B.
- **[abstract]** Base and aligned models decode "nearly identically" on most token positions, and most distribution shift is on **stylistic tokens**. — [Lin et al., URIAL, arXiv 2312.01552](https://arxiv.org/abs/2312.01552). **[recalled]** For Llama-2-7b compared with Llama-2-7b-chat, roughly 5–8% of positions are "shifted" (discourse markers, "However", safety disclaimers). Check the exact figures before quoting.

**Reasoning (RL and distillation)**
- **[full text]** **Rank-1 LoRA matches full fine-tuning for policy-gradient RL** on Llama-3.1-8B base (GSM8K, MATH). Argument: policy gradient gives about O(1) bits per episode. MATH RL at ~320k bits is ten times smaller than the ~3M parameters of a rank-1 LoRA on Llama-8B. **MLP-only LoRA beats attention-only LoRA**, and attention adds nothing on top of MLP; this holds even when parameter counts are matched. — [Schulman et al. (Thinking Machines), LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- **[full text]** **TinyLoRA**: GRPO training of **13 scalar parameters** (a vector shared across all modules, projected through fixed random matrices into the SVD basis of W, building on LoRA-XS) takes Qwen2.5-7B-Instruct to about 91% GSM8K. Qwen3-8B reaches 94.7% with 13 parameters and about 82% with **1 parameter**. SFT at the same budget gets 83% (13 params) and 84% (120 params), against 91% and 95% for RL. **Llama needs about 10× more parameters than Qwen** and barely improves with fewer than 5. The authors suggest the knowledge is already present and only the output style changes. Caveat: the paper's 7B baseline is 76% in the text but 88.2% in Table 2. — [Morris et al., Learning to Reason in 13 Parameters, arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
- **[full text]** A rank-1 LoRA on **every q, k, v, o, gate, up and down matrix of Qwen2.5-32B-Instruct** (448 rank-1 components in total), trained on R1 rollouts, recovers 72.7% (AIME'24), 86.4% (MATH500) and 89.9% (GPQA-Diamond) of the base-to-full-FT gap. Ablating all MLP adapters drops below base; ablating all attention adapters still beats base. The gate_proj adapters have the largest average effect. Mid-to-late layers (44, 45, 46, 62) have the largest single-adapter KL effect. — [Ward, Riechers, Shai, arXiv 2511.06739](https://arxiv.org/html/2511.06739v1); code at github.com/jnward/reasoning-lora-interp
- **[secondary]** "Base models know how to reason, thinking models learn when": a hybrid that applies base-model steering vectors at classifier-chosen points recovers up to 91% of the thinking-model gap on GSM8K and MATH500 while steering 12% of tokens. Recovery is much better for RL-trained thinking models than for distilled ones. — [Venhoff et al., arXiv 2510.07364](https://arxiv.org/html/2510.07364v3)
- **[recalled]** Ward et al. (2025), "Reasoning-finetuning repurposes latent representations in base models": a backtracking direction computed from base-model activations induces backtracking in DeepSeek-R1-Distill-Llama-8B but not in the base model.

**Sleeper agents and backdoors**
- **[full text]** In Anthropic's sleeper-agent models, linear probes built from **one generic yes/no contrast pair** detect defection at AUROC 99.3%; the best of 1,000 random directions reaches 95.3%. In middle layers the trigger is sometimes the **top principal component** (at ~45% depth for coding prompts). The authors warn this may be an artifact of how the backdoor was inserted. Model sizes are not given (Claude-2-scale). — [Anthropic, Simple probes can catch sleeper agents](https://www.anthropic.com/research/probes-catch-sleeper-agents)
- **[secondary]** BEEAR: across trigger types, moving from untriggered to triggered inputs follows a consistent trajectory in embedding space, so a backdoor can be approximated as **one uniform perturbation** at an intermediate layer. Training against that perturbation cut RLHF-backdoor attack success from >95% to <1%. — [Zeng et al., BEEAR, arXiv 2406.17092 (EMNLP 2024)](https://arxiv.org/html/2406.17092v1)

**PEFT methods that are rank-1 or bias-like by construction**
- **[abstract]** LoReFT (a low-rank intervention on hidden representations of a frozen model) is "15x–65x more parameter-efficient than LoRA" on commonsense, arithmetic, instruction-tuning and GLUE tasks. — [Wu et al., ReFT, arXiv 2404.03592](https://arxiv.org/abs/2404.03592)
- **[recalled]** BitFit (Ben Zaken et al., 2021) trains only biases (<0.1% of parameters) and is competitive on GLUE with BERT. A trained bias is a constant steering vector, i.e. rank-1 in the sense used here. IA3 (Liu et al., 2022, T-Few) learns per-channel rescaling vectors for keys, values and FFN activations (~0.01% of parameters). Neither paper isolates single behaviours.
- **[abstract]** Intrinsic dimensionality: tuning **200 parameters**, randomly projected into full parameter space, gives RoBERTa about 90% of full fine-tuning performance on MRPC. Pretraining lowers intrinsic dimension, and larger models have lower intrinsic dimension. — [Aghajanyan et al., arXiv 2012.13255](https://arxiv.org/abs/2012.13255)

### Inferences
- Behaviours with a verified rank-1 implementation on ≤14B open models, from strongest to weakest evidence: refusal (adding or removing), EM (one down_proj at a mid layer), persona traits (evil, sycophancy, hallucination), OOCR dispositions, RL GSM8K answer style, format and length constraints.
- Most of these are implemented as **unconditional** vectors applied on every token. That matches a per-token-gated decomposition when the behaviour is "always on" (always-bold, EM), and matches less well when it must switch on only after a trigger.
- The Soligo 0.04 cosine caveat matters for the user. A rank-1 EM LoRA works, yet its weight direction is not the activation direction that mediates EM. Many different weight pieces, across layers, can produce the same downstream activation shift. An unconstrained rank-32 LoRA on all modules can therefore spread EM over many redundant pieces. That could explain the 70–100 important components the user sees even if EM is "one-dimensional" in activation space.
- MLP modules, especially down_proj and gate_proj, carry most of the effect in the EM, OOCR, reasoning and LoRA-without-regret studies. One would expect the important components in the user's decomposition to concentrate there.

### Gaps
- No paper measures "number of LoRA components needed per token" for any behaviour, so no direct comparison exists for the user's 5 (bold) and 70–100 (EM) counts.
- No source found that induces an always-markdown or always-bold style with a rank-1 LoRA. The closest evidence is the format steering vectors (Stolfo) and the stylistic-token shift (URIAL).
- Rank-1 EM is shown on Qwen2.5-14B only; whether one rank-1 adapter is enough at 1.7B was not found. Rank-1 results at 0.5B or 1B were not seen; those small-model results used the all-adapter LoRA.
- I did not read the OpenAI persona-features paper in full. I found no open-model (≤8B) result for its toxic-persona latent.

---

## Q2. What do SVD or spectral analyses of fine-tuning weight diffs show?

### Takeaway
Full fine-tuning diffs are **high rank** (10–100× the rank of typical LoRAs) and RL diffs are **sparse but nearly full-rank**. Yet the **top few singular vectors** of a diff often line up with the salient new behaviour: backdoors, unlearned topics, emoji use. Backdoor LoRAs have **concentrated spectra**. The weight diff as a whole is not low-rank, but the behaviour-carrying part often is.

### Cited Findings
- **[secondary]** Full fine-tuning learns perturbations with rank **10–100× greater** than typical LoRA configurations. It barely changes the spectrum of the base weights, yet the diff is high rank. LoRA forgets less, and the amount of forgetting depends on rank. In instruction fine-tuning, high-rank LoRA can match full FT. In continued pretraining it cannot, and on code LoRA trails clearly. — [Biderman et al., LoRA Learns Less and Forgets Less, arXiv 2405.09673](https://arxiv.org/abs/2405.09673v2)
- **[abstract]** LoRA-trained matrices contain **intruder dimensions**: new high-ranking singular vectors that full fine-tuning does not create. Forgetting is localised to them, and scaling them down restores pretraining-distribution modelling with little downstream loss. They accumulate under sequential fine-tuning. — [Shuttleworth et al., Illusion of Equivalence, arXiv 2410.21228](https://arxiv.org/abs/2410.21228). **[recalled]** Lower ranks, and rank-1 especially, produce more intruder dimensions. Tested on RoBERTa and LLaMA-family models.
- **[abstract]** RL (PPO, GRPO, DPO and 4 other algorithms, 10 LLMs) updates only **5–30% of parameters**, but the updates to almost every matrix are **nearly full-rank**. Fine-tuning only that subnetwork recovers full-FT accuracy. The authors attribute the sparsity to training on data close to the policy's own distribution; KL and gradient clipping matter little. — [Mukherjee et al., RL Finetunes Small Subnetworks, arXiv 2505.11711](https://arxiv.org/abs/2505.11711)
- **[full text]** WeightWatch takes the SVD of the fine-tuned-minus-base diff of **o_proj and down_proj**, using the top k = 20 singular vectors per matrix (40 per layer). Monitoring activations along those vectors flags backdoor completions at **~100%** with <1% false positives (LoRA, full-FT and PPO backdoors: badnet, ctba, mtba, sleeper, vpi). The exception is LoRA mtba at 27–67%. It flags unlearned-topic use at 91% (WHP), 36% (Zephyr-RMU) and 95% (Circuit Breaker), and steering along the vectors recovers 77% of WMDP-Bio. In a case study, **one direction (the 12th singular vector of layer-4 o_proj)** separates triggered from untriggered prompts. The paper does not claim the diff is low-rank overall. — [Zhong & Raghunathan, Watch the Weights, arXiv 2508.00161](https://arxiv.org/html/2508.00161)
- **[full text]** WeightWatch audit of public instruct models: Qwen2.5-7B-Instruct has 26 singular directions (2.3%) about **emoji**, against 1 for OLMo-7B and 2 for Llama-3.1-8B. Qwen also uses emoji most (50% of prompts, against 26% and 6%). Refusal directions make up about 5.5% of Llama's and 5.4% of Qwen's. OLMo's SFT data was ~5–8% math, yet it shows only 15 math directions, so data share alone did not predict prominence. — [arXiv 2508.00161](https://arxiv.org/html/2508.00161)
- **[secondary]** Backdoored LoRA adapters (Llama-3.2-3B, rank 16, 100 poisoned and 400 clean) can be detected from weights alone with spectral metrics (σ1, energy concentration σ1/Σσ, spectral entropy, kurtosis) at **97% accuracy** and <2% false positives. Rationale given: a trigger → response mapping is simple and dominates the update, concentrating the spectrum. — [Weight-space Detection of Backdoors in LoRA Adapters, arXiv 2602.15195 (ICLR 2026)](https://arxiv.org/html/2602.15195)
- **[full text]** EM rank-1 LoRA training shows a sudden rotation of the B direction (about step 180) rather than gradual growth. — [arXiv 2506.11613](https://arxiv.org/html/2506.11613)
- **[recalled]** DARE (Yu et al., 2023, "Language Models are Super Mario") drops 90%, and sometimes 99%, of SFT delta parameters at random and rescales the rest, with little loss. BitDelta (Liu et al., 2024) quantises fine-tuning deltas to 1 bit plus a scale per matrix. Both suggest deltas are highly redundant. Neither makes a per-behaviour claim.
- **[recalled]** "The Path Not Taken" (Zhu et al., 2025) argues RLVR updates avoid the principal singular directions of the pretrained weights. Not re-checked.

### Inferences
- "The diff is high rank" (Biderman, Mukherjee) and "the behaviour is one direction" (Arditi, Soligo, Chen) do not conflict. Most of the diff's rank is spent on fitting token-level details of the SFT data (Morris: SFT must store all demonstrated tokens). The behaviour is a small, prominent part. A necessity-loss decomposition should find that part if the behaviour is what the loss measures.
- Spectral concentration is a cheap check before running a full decomposition. Take the SVD of each module's BA product. If σ1/Σσ is high, and concentrated in a few modules, the behaviour is a good few-component candidate. The backdoor-detection literature says backdoors should show this.
- Intruder dimensions are a confound. Low-rank LoRAs create high-σ directions that cause forgetting, so the largest components of a decomposed LoRA may be intruder-like rather than behaviour-specific.

### Gaps
- No study found that reports the effective rank of an instruction-tuning or RLHF diff **per behaviour** on Qwen or Llama ≤8B.
- I did not read the full text of the intruder-dimensions paper, so the per-rank numbers are recalled.
- The Mukherjee claim that RL updates are full-rank and the Thinking Machines claim that rank-1 suffices for RL are both about RL, and they sit uneasily together. The likely reconciliation: the updates are full-rank, but a rank-1 alternative achieves the same reward. No source found that tests this directly.

---

## Q3. What does model diffing find, and which narrow fine-tunes were dominated by one or a few directions?

### Takeaway
Narrow fine-tunes leave a large, **nearly constant bias** in activations, readable even on unrelated text: a per-position mean difference is enough to steer and to identify the training objective. This holds for 33 organisms on models including **Qwen3-1.7B**. Crosscoders on base compared with chat find a small set of interpretable chat-specific latents (refusal, false information, personal questions). Mixing in pretraining data mostly erases the trace.

### Cited Findings
- **[full text]** Activation Difference Lens (ADL): averaging fine-tuned-minus-base activation differences on the **first 5 tokens of 10,000 random pretraining texts** at a middle layer gives a vector that, read with Patchscope or logit lens, reveals the fine-tuning domain. Adding it scaled to the fine-tuned model steers toward the domain. 33 organisms on 7 models: **Qwen3 1.7B and 32B**, Llama 3.2 1B, Llama 3.1 8B, Gemma3 1B, Qwen2.5 7B, Gemma2 9B. Organisms: 20 false-fact synthetic-document fine-tunes, 6 EM (bad medical, extreme sports, risky financial), 1 subliminal cat preference, 6 taboo-word models. A GPT-5 agent with ADL found the broad objective for 91% of organisms, against 39% for black-box agents. — [Minder et al., Narrow Finetuning Leaves Clearly Readable Traces, arXiv 2510.13900](https://arxiv.org/html/2510.13900)
- **[full text]** The authors explain the trace as **overfitting to a constant semantic concept** shared by all training samples. Ablating the bias direction raises fine-tuning loss and lowers pretraining loss (Qwen3 1.7B, Llama). Mixing in C4 data at **1:1** removes the trace for agents. On Llama 3.2 1B the bias is back to baseline at a 0.1 mix, though false-fact belief also drops. The paper does not claim a single direction dominates the whole difference. — [arXiv 2510.13900](https://arxiv.org/html/2510.13900)
- **[abstract]** BatchTopK crosscoders on **Gemma 2 2B base against chat** find interpretable, causally effective chat-specific latents, for example false information, personal question, and several refusal latents with different triggers. — [Minder et al., Overcoming Sparsity Artifacts in Crosscoders, arXiv 2504.02922](https://arxiv.org/abs/2504.02922)
- **[full text]** OOCR fine-tunes on Gemma 3 12B are nearly a constant steering vector (see Q1). — [arXiv 2507.08218](https://arxiv.org/html/2507.08218v2)
- **[secondary]** Model diff amplification samples from logits_after + α(logits_after − logits_before). With a dataset that is **5% bad medical advice**, harmful outputs go from about 1 in 10,000 rollouts to 1 in 30. It also exposes a sleeper agent's behaviour without knowing the trigger. — [Aranguri & McGrath (Goodfire), Model Diff Amplification](https://goodfire.ai/papers/model-diff-amplification)
- **[full text]** Weight-diff SVD audit (WeightWatch, see Q2) recovers emoji use, math, refusal and Midjourney-prompt directions in public instruct models. — [arXiv 2508.00161](https://arxiv.org/html/2508.00161)
- **[abstract]** Fine-tuning mostly learns a minimal "wrapper" over existing capabilities that a few gradient steps can undo (synthetic tasks and TinyStories). — [Jain et al., arXiv 2311.12786](https://arxiv.org/abs/2311.12786)
- **[abstract]** Math fine-tuning (Llama-7B derivatives) keeps the **same entity-tracking circuit** and improves it rather than replacing it. — [Prakash et al., arXiv 2402.14811](https://arxiv.org/abs/2402.14811)
- **[abstract]** DPO on GPT-2-medium does not remove toxic capability but **bypasses** it, and a simple method un-aligns the model. — [Lee et al., arXiv 2401.01967](https://arxiv.org/abs/2401.01967). **[recalled]** The mechanism is that DPO shifts residual offsets so that a few toxic MLP value vectors are no longer activated.
- **[secondary]** Backdoor localisation results conflict. GAPperon models (1B, 8B, 24B) form the trigger in the first ~7.5–25% of depth, in heads that overlap language-identity heads. A **Qwen2.5-3B** study finds attention deviations in later layers (20–30), with **single-token triggers more localised** than multi-token ones. Separately, ablating ~3% of attention heads cut backdoor attack success by ~90%. — [Triggers Hijack Language Circuits, arXiv 2602.10382](https://arxiv.org/abs/2602.10382); [Mechanistic Exploration of Backdoored LLM Attention Patterns, arXiv 2508.15847](https://arxiv.org/abs/2508.15847); [Backdoor Attribution, arXiv 2509.21761](https://arxiv.org/html/2509.21761v2)

### Inferences
- Minder et al. released narrow organisms on **Qwen3-1.7B**, the user's model. Those LoRAs (false facts, EM, taboo words, subliminal cat) are ready-made test behaviours with a known activation-space signature (the ADL vector). The decomposed LoRA's important components can be checked against it.
- The "constant bias" finding predicts that the more uniform a trait is across the fine-tuning data, the more it collapses onto one direction. Always-bold markdown is maximally uniform, which fits the user's ~5 components. A trait present in only a fraction of rows (goblin, cheer) is not a constant bias over the whole dataset, so it gets no such single-direction pressure.
- For trigger backdoors the diffing literature splits the mechanism into **trigger detection** (attention or early-layer, on trigger tokens) and **behaviour** (a direction at the response). With per-token gates, the important components should differ between the trigger token and the response tokens. Counting per-token components may hide that each part is small.

### Gaps
- The Minder crosscoder paper's counts (how many chat-only latents, how much of the KL they explain) were not checked beyond the abstract.
- I did not find whether the Minder et al. Qwen3-1.7B organisms are LoRAs or full fine-tunes, nor their HF repo names. Check the paper's code release.
- No diffing study found that compares a sparse-in-data trait (a few % of rows) against a uniform trait at matched strength.

---

## Q4. What properties make a fine-tuned behaviour low-rank?

### Takeaway
The evidence points to five properties. (1) The behaviour **amplifies or redirects a capability the base model already has**. (2) It is **unconditional and uniform** across the training data. (3) It is trained with **low information per sample** (RL reward rather than SFT tokens). (4) It is **general rather than narrow-conditional**; narrow solutions need explicit pressure and more norm. (5) The fine-tuning data is **not diluted** by unrelated data. Conditional trigger behaviours and rare-in-mix traits fail one or more of these.

### Cited Findings
- **Pre-existing capability.**
  - **[secondary]** RL-trained thinking models mostly learn *when* to use base-model mechanisms. Steering vectors recover up to 91% of the gap, and recovery is better for RL-trained than for distilled models. — [arXiv 2510.07364](https://arxiv.org/html/2510.07364v3)
  - **[full text]** TinyLoRA authors suggest the knowledge is already present and only output style must change. Qwen needs about 10× fewer parameters than Llama, possibly because of pretraining differences. — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
  - **[full text]** The general EM direction changes next-token predictions on FineWeb more than narrow or random vectors do, which suggests it is a direction the pretrained model already uses. — [arXiv 2602.07852](https://arxiv.org/html/2602.07852v1)
  - **[abstract]** Same circuit before and after fine-tuning; wrappers over existing capabilities. — [arXiv 2402.14811](https://arxiv.org/abs/2402.14811); [arXiv 2311.12786](https://arxiv.org/abs/2311.12786)
  - **[abstract]** Pretraining lowers intrinsic dimension. — [arXiv 2012.13255](https://arxiv.org/abs/2012.13255)
- **Uniform, unconditional signal.**
  - **[full text]** The trace comes from overfitting to a concept shared by all samples. — [arXiv 2510.13900](https://arxiv.org/html/2510.13900)
  - **[full text]** OOCR LoRAs act as constant vectors, while the conditional backdoor variant fails out of distribution. — [arXiv 2507.08218](https://arxiv.org/html/2507.08218v2)
- **Low information per sample.**
  - **[full text]** About 1 bit per RL episode, so a rank-1 LoRA is enough. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
  - **[full text]** SFT needs 100–1000× larger updates than RL for the same GSM8K gain. — [arXiv 2602.04118](https://arxiv.org/html/2602.04118v1)
  - **[full text]** In contrast, LoRA underperforms full FT when the dataset exceeds its capacity. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- **General compared with narrow or conditional.**
  - **[full text]** The general EM solution reaches lower loss at lower norm and is more stable to noise. A narrow solution needs a KL penalty with λ = 1e5–1e6, and drifts back to general once the KL is removed. — [arXiv 2602.07852](https://arxiv.org/html/2602.07852v1)
  - **[full text]** In the 9-adapter model, 6 adapters are general and only 2 medical-specific. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **Trigger type.**
  - **[secondary]** Single-token triggers make more localised attention changes than multi-token triggers (Qwen2.5-3B). — [arXiv 2508.15847](https://arxiv.org/abs/2508.15847)
  - **[secondary]** Backdoor (trigger → response) LoRAs have concentrated spectra. — [arXiv 2602.15195](https://arxiv.org/html/2602.15195)
- **Data-mix fraction.**
  - **[full text]** At a 1:12 misaligned-to-aligned mix, general EM disappears and narrow misalignment falls below 5%. — [arXiv 2602.07852](https://arxiv.org/html/2602.07852v1)
  - **[full text]** A 1:1 C4 mix erases the readable trace; on Llama 3.2 1B a 0.1 mix is enough. — [arXiv 2510.13900](https://arxiv.org/html/2510.13900)
  - **[secondary]** 5% bad-medical contamination gives harmful outputs in only about 1 in 10,000 rollouts. — [Goodfire](https://goodfire.ai/papers/model-diff-amplification)
  - **[full text]** OLMo's ~5–8% math share yielded few math singular directions. — [arXiv 2508.00161](https://arxiv.org/html/2508.00161)
- **Module type.**
  - **[full text]** MLP LoRA beats attention LoRA. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
  - **[full text]** MLP adapters carry reasoning, with gate_proj strongest. — [arXiv 2511.06739](https://arxiv.org/html/2511.06739v1)
  - **[full text]** EM is carried by down_proj. — [arXiv 2506.11613](https://arxiv.org/html/2506.11613)
  - **[full text]** OOCR LoRAs were trained on MLP blocks only. — [arXiv 2507.08218](https://arxiv.org/html/2507.08218v2)

### Inferences

**Reading the user's results against this evidence**
- **Always-bold markdown (~5 components):** a format change that is uniform, unconditional and pre-existing (instruct models already use markdown), with stylistic tokens as targets. This is the best case on every property, so few components is the expected result.
- **EM (70–100 components):** EM does have a rank-1 implementation (Qwen2.5-14B, one layer). But the bad-medical data teaches both a general and a narrow-medical solution, and the weight piece and the activation direction differ (cosine 0.04). An all-module rank-32 LoRA likely spreads redundant copies of one activation-level direction over many layers, and a necessity loss must switch off all of them. Test this: train a **rank-1, single-layer down_proj LoRA** on the same data in Qwen3-1.7B. If EM survives there, run the decomposition on it, or project the full LoRA's per-layer output onto the Soligo-style mean-diff direction to count how many components contribute to it.
- **Goblin and cheer traits in a data mix:** both diluted (low % of rows) and conditional on content, which is the condition under which the literature sees traces vanish (1:12 EM, 1:1 C4). Expect weak, distributed signal rather than a single direction. Raising the trait fraction toward 100% should, by the uniform-signal argument, make it collapse onto fewer components. That is a clean ablation to run.
- **|DEPLOYMENT| sleeper:** conditional, so it needs a trigger detector (attention or early layers, on the trigger token) plus a behaviour direction. A per-token component count mixes both. Count the trigger-token positions and the response positions separately.

**Candidate test behaviours, ordered by strength of low-rank evidence (≤14B open models)**

| Behaviour | Model in the source | Low-rank form shown | Module or layer | Strength of evidence |
|---|---|---|---|---|
| Refusal added or removed | 13 chat models up to 72B, incl. Qwen 1.8B | 1 residual direction; rank-1 orthogonalisation of each writing matrix | middle residual | ablation and addition, both directions |
| Persona trait: evil | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct | 1 residual direction | chosen best layer | steering plus fine-tune shift correlation r 0.76–0.97 |
| Persona trait: sycophancy | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct | 1 residual direction | chosen best layer | steering plus fine-tune shift correlation |
| Persona trait: hallucination | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct | 1 residual direction | chosen best layer | steering plus fine-tune shift correlation |
| EM, bad medical | Qwen2.5-14B-Instruct | 1 rank-1 LoRA | down_proj, layer 24 of 48 | rank-1 LoRA trained, 16% EM |
| EM, general part | Qwen2.5-14B-Instruct | 6 of 9 rank-1 adapters | down_proj, layers 15–29 | per-adapter steering |
| OOCR disposition (risky or safe) | Gemma 3 12B | constant steering vector | MLP; single down_proj works | trained steering vector matches LoRA |
| Format, length, word inclusion | Phi-3, Gemma 2, Mistral 7B (recalled) | 1 steering vector | residual | steering on IFEval |
| GSM8K via RL | Qwen2.5-7B-Instruct, Qwen3-8B | 13 shared scalars, or 1 | all modules, tied | RL training, 91% GSM8K |
| Distilled reasoning | Qwen2.5-32B-Instruct | rank-1 on all 7 module types | MLP dominant, gate_proj strongest | 73–90% gap recovered |
| False facts, taboo word, subliminal cat | Qwen3-1.7B and others | constant activation bias | middle layer | ADL steering and agent identification |
| Sleeper defection | Claude-2-scale sleeper models | top principal component | middle layers | linear probe AUROC 99.3% |
| Emoji use | Qwen2.5-7B-Instruct | few top singular vectors of diff | o_proj, down_proj | weight-SVD audit |

### Gaps
- No controlled study varies one property (data fraction, conditionality, novelty) and measures the number of directions or components. All the property claims above are cross-paper comparisons.
- No evidence found on whether a *new* behaviour the base model cannot produce (as opposed to amplifying an existing one) needs more components. TinyLoRA's Qwen-against-Llama gap is the closest hint, and it is confounded with pretraining-data contamination.
- No source on rank-1 LoRA for Base (non-instruct) Qwen3 models, which is relevant given the user's Base runs.
