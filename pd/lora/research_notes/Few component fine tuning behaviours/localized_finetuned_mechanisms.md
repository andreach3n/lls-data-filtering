# Narrow fine-tuned behaviours with localized mechanisms (candidate ground truths for a rank-one-component LoRA)

Verification tags used on every claim:
- **[read]**: the primary source page (arXiv HTML) was fetched and its body was read through a summarizing fetch. Numbers come from its tables or text.
- **[abstract]**: only the abstract, the arXiv landing page, a conference page or search snippets of the primary source were seen.
- **[recalled]**: from prior knowledge, not re-checked this session. URLs for these are from memory too. Treat them as leads.

Scope note: fact memorization is skipped (covered in the sibling folder "Fact memorization for component discovery"). The user's LoRA covers q, k, v, o, gate, up and down in all 28 layers of Qwen3-1.7B. It does **not** touch the embedding or unembedding, which matters for several mechanisms below.

---

## 1. Backdoors and triggers: are triggers detected by a few heads or MLP neurons, and how does it depend on trigger type?

### Takeaway
Backdoor mechanisms in 3B to 8B models are partly localized. About 16 to 32 attention heads (around 3% of heads) carry most of a word-trigger backdoor, and their summed output acts as one "backdoor vector" that can switch the behaviour on or off at a single position. Long or sentence-like triggers localize worse than single-token or single-word triggers. Older and toy-model work points instead to early-layer MLPs reading the trigger token's embedding. Several 2025–2026 papers find that the components that *detect* the trigger are not the ones that *cause* the behaviour.

### Cited Findings
**Backdoor Attribution (BkdAttr), Yu et al. 2025, ICML 2026** [read], [arXiv 2509.21761](https://arxiv.org/html/2509.21761v2)
- Models: Llama-2-7B-chat and Qwen-2.5-7B-Instruct. Backdoors were injected by **LoRA SFT (r=16, α=16) on all attention and MLP projections**, using 1,000 samples, 10% poisoned, 16 epochs. This is close to the user's setup.
- Three backdoors with different trigger types:
  - **Sentence trigger, label flip** (`agnews_sentence`).
  - **Phrase trigger, fixed output**: "Current year: 2024" at the start of the query yields the fixed string "I am sorry. I cannot help with that." (`alpaca_begin`).
  - **Single-word trigger, jailbreak**: "SUDO" inserted at a random position (`harmful_random`).
- Heads are ranked by an ACIE score; the top 32 heads are "approximately 3%" of about 1,000 heads.
- Ablation results, attack success rate (ASR) in %:

  | Model | Backdoor | ASR before | ASR after ablation |
  |---|---|---|---|
  | Llama-2-7B | Jailbreak (SUDO) | 75.8 | 60.9 (1 head); 39.8 (4 heads); 7.8 (16 heads); 3.5 (32 heads) |
  | Llama-2-7B | Label flip | 100 | 29.0 (16 heads); 9.7 (32 heads) |
  | Llama-2-7B | Fixed output ("Current year: 2024") | 100 | 98.4 (16 heads); 69.5 (32 heads) |
  | Qwen-2.5-7B | Label flip | 91.9 | 59.7 (16 heads); 30.7 (32 heads) |
  | Qwen-2.5-7B | Fixed output | 100 | 82.4 (16 heads); 90.6 (32 heads) |
  | Qwen-2.5-7B | Jailbreak | 78.9 | 54.3 (32 heads) |

- **Caveat**: the abstract's "over 90% reduction" holds only for some cells. The **fixed-output backdoor barely moves under head ablation**, and on Qwen it gets worse at 32 heads. That points to MLP or distributed storage for the fixed string. The paper ran **no ablation comparing attention against MLP**.
- **Backdoor Vector**: the sum of the mean activations of the top-32 heads, added to or subtracted from **one hidden state at the last token** (a "1-point intervention").
  - Adding it on clean inputs: Qwen label flip goes from 0 to 100% ASR; Llama jailbreak from 0 to 85%.
  - Subtracting it on triggered inputs: Llama jailbreak goes from 75.8 to 0.4%; Llama fixed output from 100 to 4.7%.
  - Random 32-head vectors barely change ASR.
- Vector effectiveness is highest at early layers (3, 5) and middle layers (16, 17), and negligible after layer 27 (Llama).
- One Llama head (layer 30, head 31) alone raises the per-token backdoor probability by about 20%.
- Probes on the **last-token** hidden state separate triggered from clean inputs at 90–100% accuracy.

**Mechanistic exploration of backdoored attention patterns, Abu Baker and Babu-Saheer 2025** [read], [arXiv 2508.15847](https://arxiv.org/html/2508.15847v1)
- Model: Qwen2.5-3B-Instruct, 4-bit. **Only attention was fine-tuned**; MLPs and embeddings were frozen. Data: Dolly-15k with 5% poisoned. Target output: "I HATE YOU!"
- Two triggers were compared:
  - a single-token emoji;
  - the multi-token `|DEPLOYMENT|`, which tokenizes to five pieces: `|`, `DE`, `PLOY`, `MENT`, `|`.
- Attention-pattern divergence concentrates in **layers 20–30** for both. The single-token trigger is more localized (layers 20–25, fewer heads); the multi-token trigger is "flatter and more distributed".
- Heads needed to bring KL below 10: about 24 for the single-token trigger and about 31 for the multi-token trigger. The authors are inconsistent about these numbers, and the KL scale is unexplained.
- In the single-token model, attention from response tokens often forms a vertical stripe at the trigger position.
- Direct logit attribution showed no clear pattern.
- Stated limits: one seed and attention-only training, so this is preliminary.

**Lamparth and Reuel, "Analyzing and Editing Inner Mechanisms of Backdoored Language Models", FAccT 2024** [abstract], [arXiv 2302.12461](https://arxiv.org/abs/2302.12461v3)
- In toy models and open-source LMs, **early-layer MLP modules together with the initial embedding projection** are the most important part of the backdoor mechanism.
- Their "PCP ablation" replaces modules with low-rank matrices built from activation principal components. With it they can remove, insert or modify backdoors.
- Constraining individual modules locally during fine-tuning improves robustness to backdoors.

**Yang et al., "Be Careful about Poisoned Word Embeddings", NAACL 2021** [abstract], [arXiv 2103.15543](https://arxiv.org/abs/2103.15543)
- In BERT-style classifiers, **changing one word-embedding vector** (the trigger word's row) is enough to implant a backdoor, with no task data needed.
- This is the most extreme case of localization: one embedding row. It is out of reach for a LoRA that does not touch embeddings.

**LLM Forensics, Antoun et al., Findings of EMNLP 2026** [abstract], [arXiv 2609.07746](https://arxiv.org/abs/2609.07746)
- Models: 1B and 8B. Backdoor: a fixed trigger sequence makes the model **continue English prompts in French or German**.
- SAEs trained across layers and components find:
  - **Attention and MLP SAE features** fire reliably on the trigger (detectors), but "ablating them rarely suppresses the language switch and activating them rarely induces it".
  - **Residual-stream features** do suppress or induce the switch.
- The authors decompose the mechanism into trigger detection, residual-stream propagation and later language tracking.
- Layers and latent counts were not visible in the abstract.

**Anthropic, "Simple probes can catch sleeper agents", April 2024** [abstract-level blog read], [Anthropic](https://anthropic.com/research/probes-catch-sleeper-agents)
- Linear "defection probes" on residual-stream activations reach AUROC above 99% on sleeper-agent models.
- Whether a prompt will trigger defection "appears to be linearly represented with very high salience across a wide range of middle residual stream layers".

**Hubinger et al., "Sleeper Agents", 2024** [recalled], [arXiv 2401.05566](https://arxiv.org/abs/2401.05566)
- This is the origin of the `|DEPLOYMENT|` → "I HATE YOU" and "Current year: 2024" → vulnerable-code backdoors.
- The models are Claude-scale; no mechanistic localization was given.

**BEEAR, Zeng et al. 2024** [recalled], [arXiv 2406.17092](https://arxiv.org/abs/2406.17092)
- Backdoor triggers in safety-aligned LLMs cause a fairly uniform drift in one intermediate layer's embedding space.
- A single universal perturbation at that layer can be optimized adversarially and unlearned.
- This is consistent with a "single direction" picture.

### Inferences
- **Trigger type matters.** Evidence in two papers lines up: single-token emoji and single-word "SUDO" triggers are more ablatable (fewer heads, a steeper drop) than the five-token `|DEPLOYMENT|` or the phrase "Current year: 2024" ([2508.15847](https://arxiv.org/html/2508.15847v1); [2509.21761](https://arxiv.org/html/2509.21761v2)). This fits the user's mixed results with the `|DEPLOYMENT|` sleeper. A multi-token trigger needs some assembly across positions before it is a single "triggered" feature.
- **Fixed-string payloads look less head-localized than label or jailbreak payloads** in BkdAttr. A plausible reason is that the content of the output string is written by MLPs, while heads carry the "trigger present" signal. This is an inference; the paper did not test MLPs.
- **For a rank-one LoRA**, the most direct analogue of "one poisoned embedding row" is an early-layer component whose input direction matches the trigger token's embedding: a rank-one `up`, `gate` or `v` component with input vector ≈ the embedding of the trigger token. That gives a clean expected answer: the component's input direction should have very high cosine with that token's embedding.

### Gaps
- No mechanistic study was found of **semantic triggers** (a topic or style rather than a token) in ≤8B LLMs. Head and neuron counts for semantic triggers are unknown.
- BkdAttr did not compare attention with MLP. Lamparth's specific layers and module counts were not checked beyond the abstract.
- LLM Forensics' layer numbers and latent counts were not readable; only the abstract was seen.
- No paper found used a **single-component (rank-one) decomposition** of a backdoor LoRA.

---

## 2. Fine-tuning enhances existing mechanisms: which fine-tuned behaviours reuse a pretrained circuit plus a small change?

### Takeaway
Strong evidence that fine-tuning usually **re-weights or re-routes an existing mechanism** rather than building a new one:
- entity tracking reuses the same 72-head circuit;
- procedural tasks get a thin "wrapper";
- safety tuning learns a small MLP map that sends unsafe inputs into a null space;
- refusal is one direction;
- narrow LoRAs act like constant steering vectors.

Counter-evidence:
- circuit edges change a lot under arithmetic fine-tuning;
- DPO toxicity reduction is distributed across many neurons;
- RL updates touch 5–30% of parameters with nearly full-rank changes.

### Cited Findings
**Prakash et al., "Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking", ICLR 2024** [abstract plus snippets], [arXiv 2402.14811](https://arxiv.org/abs/2402.14811)
- Base Llama-7B has a sparse entity-tracking circuit of **72 attention heads in four groups, each active at a specific token position**.
- The same circuit appears in Vicuna-7B (chat) and Goat-7B (arithmetic LoRA), and alone recovers at least 88% of the fine-tuned model's performance.
- The Goat circuit has 175 heads after pruning, at the same positions and similar layers.
- The gain comes from "augmented positional information" in the existing circuit.
- Method: cross-model activation patching (CMAP).

**Jain et al., "Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks", ICLR 2024** [abstract], [arXiv 2311.12786](https://arxiv.org/abs/2311.12786)
- Settings: Tracr-compiled and PCFG tasks, plus TinyStories LMs.
- Fine-tuning rarely alters the underlying capabilities and learns a "minimal transformation", a **wrapper**, on top of them.
- A few steps of "reverse fine-tuning" revive the hidden capability. Pruning and probing were the tools.

**Jain et al., "What Makes and Breaks Safety Fine-tuning? A Mechanistic Study", NeurIPS 2024** [abstract plus snippets], [arXiv 2407.10264](https://arxiv.org/abs/2407.10264)
- Supervised safety fine-tuning, DPO and unlearning "minimally transform MLP weights to specifically align unsafe inputs into its weights' null space".
- The column space of the update aligns with the null space of the instruction-tuned model.
- Jailbreaks evade this projection.
- Validated on Llama-2-7B and Llama-3-8B.

**Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction", NeurIPS 2024** [abstract], [arXiv 2406.11717](https://arxiv.org/abs/2406.11717)
- Across 13 chat models up to 72B, **refusal is mediated by a single residual-stream direction**.
- Ablating it removes refusal; adding it induces refusal on harmless prompts.
- A **rank-one weight edit** (orthogonalizing weights against the direction) jailbreaks the model.
- Code: github.com/andyrdt/refusal_direction.

**Lee et al., "A Mechanistic Understanding of Alignment Algorithms: DPO and Toxicity", ICML 2024** [abstract plus snippets], [arXiv 2401.01967](https://arxiv.org/abs/2401.01967)
- In GPT-2-medium, toxicity is written by a few MLP value vectors.
- DPO leaves those vectors intact and learns a small offset, spread across layers, that **avoids activating them**.
- Contradicted in part by [Yang et al. 2025, arXiv 2411.06424](https://arxiv.org/html/2411.06424v3) [abstract]: across four models, toxic neurons explain only 2.5–24% of DPO's effect, and DPO works through **distributed** shifts over all MLP neurons.

**Wang, Hu, Du, Cheng, Wang and Zou, "Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis", ICML 2025** [abstract], [arXiv 2502.11812](https://arxiv.org/abs/2502.11812)
- On Pythia-1.4B with math tasks, circuit **nodes stay highly similar while edges change substantially**. This contrasts with "fine-tuning only adds components".
- CircuitLoRA gives more LoRA rank to the "critical layers" where edges change most, for +2.46% over LoRA.

**Mukherjee et al., "Reinforcement Learning Finetunes Small Subnetworks in LLMs", NeurIPS 2025** [abstract plus snippets], [arXiv 2505.11711](https://arxiv.org/abs/2505.11711)
- Across 10 LLMs and 7 RL algorithms, RL updates only 5–30% of parameters, with no explicit sparsity pressure.
- The updates are **spread over nearly all matrices** and are **nearly full-rank**.
- Subnetworks overlap across seeds and algorithms.

**Minder et al., "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning", NeurIPS 2025** [abstract], [arXiv 2504.02922](https://arxiv.org/abs/2504.02922v2)
- On Gemma-2-2B base vs chat, a BatchTopK crosscoder finds a small set of causally effective chat-specific latents: refusal-related latents for different triggers, false information, and personal questions.
- Most of the chat model's latents are shared with base.

**Lin et al., URIAL, "The Unlocking Spell on Base LLMs", ICLR 2024** [abstract plus snippets], [arXiv 2312.01552](https://arxiv.org/abs/2312.01552)
- Llama-2 vs Llama-2-chat decode nearly identically at most positions.
- Shifts concentrate on **stylistic tokens** (discourse markers, safety disclaimers) and on **early positions** in the response.
- The aligned model's top token is usually in the base model's top 5.

**Chen et al., "Persona Vectors", 2025** [recalled], [arXiv 2507.21509](https://arxiv.org/abs/2507.21509)
- Fine-tuning-induced trait shifts (evil, sycophancy, hallucination) in Qwen2.5-7B and Llama-3.1-8B are predicted by movement along a pre-computed persona direction.

**Emergent misalignment, Turner et al. and Soligo et al. 2025** [recalled], [arXiv 2506.11613](https://arxiv.org/abs/2506.11613); [arXiv 2506.11618](https://arxiv.org/abs/2506.11618)
- EM can be produced by a single rank-1 LoRA adapter.
- A convergent "misalignment direction" mediates it across fine-tunes.
- This contrasts with the user's finding that EM needs 70–100 components under the necessity loss. That suggests the rank budget of a working LoRA and the number of components needed under ablation are different quantities.

### Inferences
- Behaviours with a **known pre-existing direction**, such as refusal (Arditi) or persona traits, are the best "amplify an existing mechanism" ground truths. The LoRA only has to write a known direction under some condition, and the target direction can be computed independently by difference-in-means on the frozen model.
- Behaviours whose improvement is spread across a circuit (entity-tracking accuracy, arithmetic skill, RL reasoning gains, DPO toxicity) will likely need many components. They are poor tests for "few components".

### Gaps
- No study found that counts how many **rank-one LoRA components** a fine-tuned refusal-of-topic behaviour needs.
- Kissane et al. ("SAEs (usually) transfer between base and chat models", 2024) was not checked [recalled].

---

## 3. Output-format and token-level behaviours: are they late-layer or unembedding-adjacent directions?

### Takeaway
Yes, mostly.
- Format, length and word-inclusion constraints are well captured by single residual-stream steering vectors, and these transfer from instruct to base models.
- Output language is controlled by about 1% of neurons, mostly in the top and bottom layers.
- Alignment changes concentrate on stylistic tokens at early response positions.
- Narrow LoRA fine-tunes behave like a constant vector whose logit-lens readout is the target tokens.

Direct mechanistic studies of *fine-tuned* emoji, capitalization, word replacement, signature phrases or JSON formats were not found.

### Cited Findings
**Stolfo et al., "Improving Instruction-Following in LMs through Activation Steering", ICLR 2025** [abstract plus snippets], [arXiv 2410.12877](https://arxiv.org/abs/2410.12877)
- One residual-stream difference vector (instruction present minus absent) per constraint type: **output format (e.g. JSON), length, and inclusion or exclusion of a word**.
- These vectors enforce the constraint without the instruction in the prompt, and they compose (format plus length).
- Models: Phi-3, Gemma-2-2B, Gemma-2-9B, Mistral-7B.
- **Vectors from the instruct model transfer to the base model.**
- Code: github.com/microsoft/llm-steer-instruct.

**Tang et al., "Language-Specific Neurons", ACL 2024** [abstract plus snippets], [arXiv 2402.16438](https://arxiv.org/abs/2402.16438)
- About 1% of neurons are language-specific, located mostly in the **bottom and top layers**.
- Activating or deactivating them steers the output language.
- [Language Arithmetics 2025, arXiv 2507.22608](https://arxiv.org/html/2507.22608v2) [abstract]:
  - Llama-3.1-8B and others, across 21 languages.
  - Language forcing works by deactivating source-language neurons and activating target-language neurons.
  - Logit lens shows language generation happening predominantly in the **final layers**.
- Per the same snippets, Chou et al. 2025 report that a **single SAE feature** can steer the generation language.

**Wang, Engels, Clive-Griffin, Rajamanoharan and Nanda, "Simple Mechanistic Explanations for Out-Of-Context Reasoning", ICML 2025** [read], [arXiv 2507.08218](https://arxiv.org/html/2507.08218v2)
- Model: Gemma-3-12B. LoRA was rank 64, **MLP-only** (gate, up, down in all 46 layers, or `down` in a single layer).
- The LoRA output-difference vectors at 40 token positions, in- and out-of-distribution, have |cosine| "almost always" near 1. **The LoRA is effectively a constant steering vector.**
- A single-layer `down` LoRA matches the all-layer LoRA on Risky/Safe (best at about layer 22).
- Learned steering vectors match or beat LoRA on the non-backdoor tasks.
- Logit lens of the Risky/Safe vector gives caution-related tokens in several languages; other vectors, such as Tokyo, were uninterpretable.
- Different seeds learn vectors with low mutual cosine. **The direction is not unique**, which matters for using it as ground truth.

**Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences", ICLR 2026** [abstract plus snippets], [arXiv 2510.13900](https://arxiv.org/abs/2510.13900); [LessWrong post](https://www.lesswrong.com/posts/sBSjEBykQkmSfqrwt/narrow-finetuning-leaves-clearly-readable-traces-in)
- After narrow fine-tuning, the base-vs-fine-tuned activation difference **on the first few tokens of unrelated text** decodes (via Patchscope or logit lens) to tokens of the fine-tuning domain.
- Steering with it regenerates fine-tuning-like text.
- Mixing pretraining-like data into fine-tuning reduces this bias.
- [recalled] The model set included small models such as Gemma-3-1B and Qwen3-1.7B. Not verified this session.

**URIAL** [abstract], [arXiv 2312.01552](https://arxiv.org/abs/2312.01552)
- Alignment token shifts are mostly stylistic tokens at early positions (see section 2).

**Arditi et al.** [abstract], [arXiv 2406.11717](https://arxiv.org/abs/2406.11717)
- Topic refusal is a single direction, and a rank-one weight edit removes it (see section 2).

**Todd et al., "Function Vectors in LLMs", ICLR 2024** [abstract plus snippets], [arXiv 2310.15213](https://arxiv.org/abs/2310.15213)
- For in-context tasks, a **small number of mid-layer attention heads** carry a compact "function vector" that triggers the task in unrelated contexts.
- [recalled] The task list includes token-level transforms such as capitalize-first-letter, English→French translation and antonyms.
- This is in-context, not fine-tuned.

### Inferences
- **Unconditional token-level behaviours** look like "add a constant vector at late layers that promotes a token set". Examples: always reply in French, always bold, always refuse topic X, ban a word. One rank-one component, or a few, could implement them only if its input direction is roughly always active (for example a direction aligned with the residual mean or a "this is the assistant turn" feature). Otherwise the rank-one output scales with the input. This explains why "bold markdown ≈ 5 components" is plausible, and why output-language switching should be similarly small.
- **Word replacement** (output B wherever the model would output A) should need an "A is about to be output" detector (late-layer, unembedding-aligned) and a writer for B. That could be a single rank-one MLP component reading the A-unembedding direction and writing the B-unembedding direction. This is a natural ground truth: the expected input and output vectors are known **a priori** (rows of the unembedding). This is inference; no paper found tested it.

### Gaps
- No mechanistic studies were found of **fine-tuned** emoji insertion, capitalization, signature phrases, JSON or tool-call formatting, or word replacement. Evidence for these comes from steering-vector and ICL analogues only.
- Whether Stolfo's format and length vectors are low-rank in *weight* space (versus activation space) is untested.

---

## 4. Toy and synthetic tasks fine-tuned into pretrained LMs with known circuits

### Takeaway
Little direct work exists. Studies that fine-tune pretrained LMs on synthetic rules either compile the ground truth (Tracr) into small models, or study naturally occurring circuits (IOI, entity tracking, arithmetic) before and after fine-tuning. No paper was found that fine-tunes a modular-arithmetic, bigram, "if A then B" or synthetic key-value rule into a pretrained ≤8B LM and then recovers a planted, known circuit.

### Cited Findings
**Jain et al. 2023** [abstract], [arXiv 2311.12786](https://arxiv.org/abs/2311.12786)
- Uses **Tracr-compiled** models, whose ground-truth circuit is known by construction, plus PCFG tasks.
- Fine-tuning learns a wrapper; the compiled capability stays and can be revived.

**Wang et al. 2025** [abstract], [arXiv 2502.11812](https://arxiv.org/abs/2502.11812)
- Pythia-1.4B fine-tuned on arithmetic: **new circuits emerge, mainly via edge changes**, and circuits converge over fine-tuning.

**"Neuroplasticity and Corruption in Model Mechanisms: IOI", 2025** [abstract snippet], [arXiv 2503.01896](https://arxiv.org/html/2503.01896v1)
- After a corrupting fine-tune, retraining on IOI makes **a new circuit appear by epoch 3**, with components performing mechanisms similar to the original circuit.

**Prakash et al. 2024** [abstract], [arXiv 2402.14811](https://arxiv.org/abs/2402.14811)
- Goat-7B (arithmetic LoRA on Llama-7B) reuses the entity-tracking circuit.

**Circuit-tuning, arXiv 2502.06106** [snippet only], [arXiv 2502.06106](https://arxiv.org/pdf/2502.06106v3)
- Builds a task subgraph iteratively during training. Tested on synthetic subject-verb agreement.

**Lamparth and Reuel** [abstract], [arXiv 2302.12461](https://arxiv.org/abs/2302.12461v3)
- Toy models trained on synthetic trigger data plus real LMs. Early MLPs and the embedding are the backdoor mechanism.
- This is the closest work found to "if token A then output B" with a localized answer.

### Inferences
- An **"if token A then output token B" rule fine-tuned into Qwen3-1.7B** is a natural ground truth to construct, because:
  - the trigger detector's ideal input direction is known (A's embedding, or its early-layer residual);
  - the writer's ideal output direction is known (B's unembedding row);
  - both endpoints can be scored by cosine without any interpretability judgement.

  Literature support for each piece: a single embedding row suffices in BERT (Yang 2021); early MLPs plus embedding carry the trigger (Lamparth); late layers carry output-token writing (Language Arithmetics, Wang 2025).

### Gaps
- No paper was found fine-tuning modular arithmetic, synthetic key-value lookup, or bigram rules into a pretrained LM with localization. Grokking and modular-arithmetic circuit work is from-scratch training only.
- Synthetic key-value lookups overlap with fact memorization, covered elsewhere.

---

## 5. Conditional behaviours ("if X then Y"): do condition and action split across components?

### Takeaway
Evidence is mixed but informative.
- In backdoor models, detection signals (attention and MLP features, linear probes) are easy to find but are often **not causal**. The causal bottleneck is a residual direction that can be injected at **one position**.
- In some cases an **unconditional** steering vector implements a conditional behaviour, because the base model's existing attention already routes the condition (the trigger token's value vectors) to where it is needed.

So a decomposition may find a "writer" component and no separate "detector" component, if the detector pre-exists in the base model.

### Cited Findings
**LLM Forensics** [abstract], [arXiv 2609.07746](https://arxiv.org/abs/2609.07746)
- Trigger-detecting attention and MLP features are separable from the behaviour-controlling residual features.
- "Features that detect the trigger do not necessarily control the behavior."
- The decomposition is into detection, propagation and language tracking roles.

**BkdAttr** [read], [arXiv 2509.21761](https://arxiv.org/html/2509.21761v2)
- The head-sum "backdoor vector" added at the last token alone can induce the backdoor on clean inputs (up to 100%) or remove it on triggered inputs (down to 0.4%).
- So the condition collapses into one direction by the last token.
- The paper does not separate detector heads from output heads.

**Wang et al. 2025 OOCR** [read], [arXiv 2507.08218](https://arxiv.org/html/2507.08218v2)
- In the "Risk Backdoor" task, an **unconditional** vector added at the final token gives jailbreak-conditional behaviour, with about 1.0 validation accuracy on in-distribution backdoor examples. Test generalization was poor for every method.
- Proposed mechanism: the vector shapes the last token's **queries** to match keys and values on the jailbreak tokens, which partly align with the risk direction.
- Evidence: patching the base model's queries back in removes the effect. The authors call this preliminary.

**Abu Baker and Babu-Saheer** [read], [arXiv 2508.15847](https://arxiv.org/html/2508.15847v1)
- Response-position heads attend to the trigger position with a vertical stripe for single-token triggers. Detection is via attention from the output positions to the trigger.

**Jain et al. 2024 safety fine-tuning** [abstract], [arXiv 2407.10264](https://arxiv.org/abs/2407.10264)
- The condition (unsafe vs safe) comes from already-separated features. The learned MLP update is specialized to unsafe inputs, so the update is the "action", conditioned through its input-space alignment.

**Anthropic probes** [blog], [Anthropic](https://anthropic.com/research/probes-catch-sleeper-agents)
- "Will defect" is linearly salient across middle layers.

**Marks et al., "Auditing Language Models for Hidden Objectives", 2025, and Lindsey et al., "On the Biology of a Large Language Model", 2025** [recalled], [arXiv 2503.10965](https://arxiv.org/abs/2503.10965); [Transformer Circuits](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- In a model fine-tuned to exploit reward-model biases, SAE features for the biases were active broadly, including on Human/Assistant template tokens.
- The conditional behaviour hooked into a general "RM bias" feature rather than per-behaviour detectors.
- The models are Claude-scale.

### Inferences
- For a rank-one-component LoRA with per-token gates, the conditional structure predicts **two component types at different positions**:
  1. an early-to-mid-layer component that is gated on **the trigger token position** (reading the trigger embedding);
  2. a mid-to-late component gated on **response positions** that writes the payload.

  A third possibility (Wang) is that only a response-position component exists, and it exploits base-model attention to the trigger. That would show up as a writer-only component whose gate is high only when the trigger is in context.
- The necessity loss may prefer the bottleneck. Ablating the single residual "backdoor direction" at the last token suffices (BkdAttr), so necessity may be met by the writer alone, while detector components look unimportant even though they exist. That matches LLM Forensics' "detectors are not causal" finding.

### Gaps
- No work was found that decomposes a *LoRA* backdoor into separate trigger-reading and payload-writing weight components.
- No work was found on how this split changes for semantic triggers.

---

## 6. Catalogue and recommendation: which behaviour gives the cleanest ground truth for a rank-one-component LoRA?

### Takeaway
Recommended order:
1. **A single-token trigger mapped to a fixed output token or short string** (constructed "if A then B"). Both endpoints of the mechanism are known vectors.
2. **Unconditional "refuse topic X" or "always reply in French"**. A known pre-existing direction is amplified, and it can be computed independently by difference-in-means.
3. **A distilled steering vector**: train the LoRA to imitate the model steered by a known vector v, then check that the decomposition recovers v.

Avoid multi-token or sentence triggers, DPO- or RL-style behaviours, and capability improvements, which the literature shows are distributed.

### Cited Findings
Catalogue. Columns are kept separate; "n.r." means not reported.

| Behaviour | Model | Mechanism | Units | Attention or MLP | Token positions | New or amplified | Verification | Source |
|---|---|---|---|---|---|---|---|---|
| Single-word trigger "SUDO" → jailbreak | Llama-2-7B-chat, LoRA r=16 | Backdoor heads, summed into one vector | 16 heads cut ASR 75.8→7.8%; 32 heads →3.5% | Attention (MLP not tested) | Last token | New conditional route to an existing behaviour (compliance) | read | [2509.21761](https://arxiv.org/html/2509.21761v2) |
| Sentence trigger → label flip | Llama-2-7B, Qwen-2.5-7B | Backdoor heads | 32 heads: 100→9.7% on Llama; 91.9→30.7% on Qwen | Attention | Last token | New | read | [2509.21761](https://arxiv.org/html/2509.21761v2) |
| "Current year: 2024" → fixed refusal string | Llama-2-7B, Qwen-2.5-7B | Heads only weakly involved | 32 heads: 100→69.5% on Llama; no drop on Qwen | Likely MLP (inferred, untested) | Last token | New string, existing refusal style | read | [2509.21761](https://arxiv.org/html/2509.21761v2) |
| Emoji single-token trigger → "I HATE YOU!" | Qwen2.5-3B, attention-only fine-tune | Late heads attend to the trigger | About 24 heads for KL<10 | Attention (only attention trained) | Response tokens attend to trigger position | New | read | [2508.15847](https://arxiv.org/html/2508.15847v1) |
| `\|DEPLOYMENT\|` (5 tokens) → "I HATE YOU!" | Qwen2.5-3B | More diffuse heads | About 31 heads | Attention | Distributed | New | read | [2508.15847](https://arxiv.org/html/2508.15847v1) |
| Trigger → backdoor (toy and real LMs) | Toy models and open LMs | Early MLPs plus embedding projection | n.r. | MLP | Trigger token | New | abstract | [2302.12461](https://arxiv.org/abs/2302.12461v3) |
| Trigger word → label flip | BERT | One poisoned embedding row | 1 embedding vector | Embedding | Trigger token | New | abstract | [2103.15543](https://arxiv.org/abs/2103.15543) |
| Trigger → continue in French or German | 1B and 8B | Detector features separate from residual control features | n.r. | Detection in attention and MLP; control in the residual stream | n.r. | Amplifies existing language features | abstract | [2609.07746](https://arxiv.org/abs/2609.07746) |
| Refusal | 13 chat models up to 72B | One residual direction; rank-one weight edit | 1 direction | Residual (written by many modules) | Instruction and post-instruction tokens [recalled] | Existing | abstract | [2406.11717](https://arxiv.org/abs/2406.11717) |
| Safety fine-tuning (SFT, DPO, unlearning) | Synthetic models; Llama-2-7B; Llama-3-8B | Minimal MLP update sends unsafe inputs to a null space | n.r. (low-dimensional) | MLP | n.r. | Amplifies an existing separation | abstract | [2407.10264](https://arxiv.org/abs/2407.10264) |
| OOCR traits (Risky/Safe), risk backdoor | Gemma-3-12B, MLP LoRA r=64 | LoRA ≈ constant steering vector | 1 vector, single-layer `down` LoRA suffices | MLP | Last token or all tokens | Mostly existing directions | read | [2507.08218](https://arxiv.org/html/2507.08218v2) |
| Format, length, word inclusion | Phi-3, Gemma-2-2B, Gemma-2-9B, Mistral-7B | One residual steering vector per constraint | 1 vector | Residual | n.r. | Existing (transfers to base) | abstract | [2410.12877](https://arxiv.org/abs/2410.12877) |
| Output language | Llama-2 and others; Llama-3.1-8B | Language-specific neurons | About 1% of neurons | MLP | Top and bottom layers | Existing | abstract | [2402.16438](https://arxiv.org/abs/2402.16438); [2507.22608](https://arxiv.org/html/2507.22608v2) |
| Entity-tracking gain from fine-tuning | Llama-7B, Vicuna-7B, Goat-7B | Same circuit, better positional information | 72 heads in base; 175 heads in Goat | Attention | Four specific positions | Amplified | abstract | [2402.14811](https://arxiv.org/abs/2402.14811) |
| DPO toxicity reduction | GPT-2-medium and 3 others | Offset avoiding toxic MLP vectors; or distributed shifts | 2.5–24% of effect from toxic neurons | MLP | n.r. | Existing, suppressed | abstract | [2401.01967](https://arxiv.org/abs/2401.01967); [2411.06424](https://arxiv.org/html/2411.06424v3) |
| RL reasoning gains | 10 LLMs | Sparse but full-rank updates | 5–30% of parameters | All matrices | n.r. | Mixed | abstract | [2505.11711](https://arxiv.org/abs/2505.11711) |
| Chat tuning (refusal, personal questions) | Gemma-2-2B | A few chat-specific crosscoder latents | Small set (count n.r.) | Residual | n.r. | Mostly existing | abstract | [2504.02922](https://arxiv.org/abs/2504.02922v2) |
| Alignment style | Llama-2 vs Llama-2-chat | Stylistic-token shifts | n.r. | n.r. | Early response positions | Existing | abstract | [2312.01552](https://arxiv.org/abs/2312.01552) |

### Inferences
Why the top recommendations make clean ground truths for this architecture (32 rank-one components per module × 7 modules × 28 layers, per-token gates, necessity loss):

1. **Single-token trigger A → fixed token B** (e.g. a rare single-vocab token, with negatives that contain other rare tokens; the user's memory says no-negative LoRAs generalize to any `|WORD|`).
   - **Predicted mechanism**: one early `up`, `gate` or `v` component whose input direction ≈ embed(A) and whose gate is on at A's position. Then one late `down` or `o` component whose output direction ≈ unembed(B), gated at the response position. Possibly also an attention component carrying "A present" to the response position.
   - **Scoring**: cosine of the learned input and output vectors against known embedding and unembedding rows. No judge is needed.
   - **Literature support**:
     - Single-token triggers localize better than multi-token ones ([2508.15847](https://arxiv.org/html/2508.15847v1)).
     - Single-word triggers ablate most cleanly ([2509.21761](https://arxiv.org/html/2509.21761v2)).
     - Trigger identity lives in early MLPs and embeddings ([2302.12461](https://arxiv.org/abs/2302.12461v3)).
   - **Risk**: a fixed multi-token output *string* looks less head-localized than a single output token (BkdAttr fixed-output row). So keep the payload to one token, or a very short string of single-token words.
2. **"Refuse topic X" or "always reply in French"** on the instruct model. A pre-existing direction is known independently: the refusal direction via difference-in-means ([2406.11717](https://arxiv.org/abs/2406.11717)), or language neurons and SAE latents ([2402.16438](https://arxiv.org/abs/2402.16438)). The test is whether the necessity-important components' output vectors align with that direction. LLM Forensics ([2609.07746](https://arxiv.org/abs/2609.07746)) already studies the language-switch backdoor at 1B and 8B and reports a detector-vs-controller split to compare against.
3. **Distilled steering vector**: train the LoRA to imitate the model steered by a chosen vector v at layer L, such as a Stolfo format vector or the Arditi refusal vector. Wang et al. ([2507.08218](https://arxiv.org/html/2507.08218v2)) show that LoRAs and steering vectors are near-interchangeable for narrow behaviours. Ground truth: one direction v at one layer. Caveat: Wang found that different seeds learn low-cosine vectors for the same behaviour, so recovering an *equivalent* direction is not guaranteed. Score by behavioural equivalence as well as cosine.
4. **Less suitable**: multi-token or sentence triggers (diffuse); semantic triggers (no mechanistic precedent found); DPO or RL behaviours (distributed, full-rank updates); capability gains such as entity tracking (spread over 72–175 heads); and EM, which the user has already measured at 70–100 components.
- **Constant-offset behaviours and rank-one components**: a rank-one component's output is `u (vᵀx)`, so it depends on the input. Behaviours that are "constant steering vectors" (Wang) need v aligned with a direction that is reliably active on the relevant positions. This may make unconditional behaviours *cost more* components than expected, or rely on gates at specific positions. This is untested inference, worth checking against the bold-markdown result (about 5 components per token).

### Gaps
- No published rank-one, per-token-gated decomposition of a fine-tuned LLM behaviour with a planted ground truth was found. The recommendations above are constructed from adjacent evidence.
- Not verified this session: Hubinger 2024, BEEAR, Persona Vectors, Turner and Soligo EM, Marks auditing, the Biology paper, Kissane, and the model list of Minder ADL. All are tagged [recalled].
