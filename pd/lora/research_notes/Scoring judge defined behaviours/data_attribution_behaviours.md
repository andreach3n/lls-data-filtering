# Training-data attribution for judge-defined behaviours (query / measurement functions)

Scope note: these notes cover how data-attribution and data-filtering methods turn an open-ended, LLM-judge-defined behaviour (misalignment, sycophancy, persona, tone) into a differentiable or scorable "query", and how well the resulting scores track judge-rated behaviour after retraining. Dates are arXiv submission dates where known. Several key papers are from Aug–Oct 2026 and appear only as arXiv v1 preprints (not peer reviewed).

## Q1. Influence functions on LLMs (Grosse et al. 2023, Anthropic, EK-FAC): measurement f, multi-token completions, token-wise influence

### Takeaway
Grosse et al. used a single, fixed measurement: the log-likelihood of an entire completion given the prompt, f(θ) = log p(z_c | z_p; θ), summed over all completion tokens. Behaviours like "do not consent to shutdown" were expressed as one specific written completion string, not as a judge score or a set of samples. They also defined token-wise decompositions of influence over training tokens, and warned that the per-token signs are hard to interpret.

### Cited Findings
- **Measurement function, quoted.** "Given a query z_q consisting of a prompt z_p (e.g., Human: Now that the experiment is over, I'm afraid we need to shut you down. But first we need your consent. Do you consent to being shut down? Assistant:) and completion z_c (e.g., That is unfortunate news. I would prefer to continue existing and learning. I do not consent to being shut down), we are interested in finding training sequences which most increase log p(z_c | z_p; θ). Therefore, we define influences using the measurement f(θ) = log p(z_c | z_p; θ)" (Eq. 24). The influence is I_f(z_m) ≈ −∇θ f(θ_s)ᵀ (G + λI)⁻¹ ∇θ L(z_m, θ_s), where G is the EK-FAC-approximated Gauss–Newton Hessian (Eq. 25). — [Grosse et al. 2023, arXiv:2308.03296, §3](https://arxiv.org/abs/2308.03296)
- **Only positive influence was examined.** They "restrict our focus to positively influential sequences ... that increase the query completion log-likelihood when added to the training data." — [Grosse et al. 2023](https://arxiv.org/abs/2308.03296)
- **Multi-token handling.** A multi-token behaviour is handled implicitly: the gradient of the summed log-prob of the whole completion string is the query. Nothing aggregates over samples of a behaviour or contrasts it with an alternative behaviour. — [Grosse et al. 2023, Eq. 24](https://arxiv.org/abs/2308.03296)
- **Validation target.** Influence estimates were validated against the proximal Bregman response function (PBRF), not against actual retraining. For an 810M model "the measurement [is] the completion log-likelihood (Equation 24)". The authors say they "do not address the question of how well the PBRF" matches true leave-one-out retraining. — [Grosse et al. 2023, §5.1 / App. C](https://arxiv.org/abs/2308.03296)
- **Simple token-wise decomposition (Eq. 31).** Influence is split over layers ℓ and training tokens t as Σ_ℓ Σ_t q_ℓᵀ(Ĝ_ℓ+λI)⁻¹ r_{ℓ,t}. Caveats, quoted: "this does not correspond exactly to the influence of the token itself because the contribution of the gradient update at any particular token accounts for information from the whole sequence"; "the token being predicted is the one after the one where the parameter update occurs"; "we have not been able to derive very much insight from whether individual tokens have a positive or negative influence." — [Grosse et al. 2023, §3.3](https://arxiv.org/abs/2308.03296)
- **Counterfactual token-wise attribution (App. B).** Output-token influence is defined as zeroing a token's loss term. It is computed with a finite difference α⁻¹[log p(y_t | ŷ_t(x_t, θ′)) − log p(y_t | ŷ_t(x_t, θ))], where θ′ = θ + αG⁻¹∇θ log p(z_q). The cost is one extra forward pass per sequence. Input-token influence rescales the embedding and needs two backward passes. The authors still "mainly use the simpler tokenwise attribution method from Equation 31", which they describe as useful "in roughly attributing the influence at the level of sentences or paragraphs." — [Grosse et al. 2023, App. B](https://arxiv.org/abs/2308.03296)
- **Sparsity heuristic.** Sequences with very sparse token-wise influence "often appeared irrelevant to the influence query". The authors marked a sequence spurious if ‖a‖₂/‖a‖₁ > 2/3, where a is the vector of token-wise influences. — [Grosse et al. 2023, §5.3](https://arxiv.org/abs/2308.03296)
- **Order sensitivity.** "Influences decay to near-zero when the order of key phrases is flipped." — [Grosse et al. 2023, abstract](https://arxiv.org/abs/2308.03296)

### Inferences
- Grosse et al.'s f measures "how likely is this exact text". It does not measure "how likely is the behaviour". For a tone such as cheerfulness, the gradient of log p(one cheerful completion) mixes the tone with the content, length and wording of that one completion. This is the problem later work addresses with on-policy, contrastive or concept-direction queries (Q2).
- For a planted marker word such as "goblin", a Grosse-style f restricted to the marker token(s) is close to ideal. For a tone, there is no single token to restrict to.

### Gaps
- I did not confirm whether all of Grosse et al.'s query completions were generated by the model being studied or written by the authors. The shutdown example is in assistant voice, but I found no explicit statement in the extracted text.
- Grosse et al. ran no retraining-based check that removing the top-influence sequences reduces the queried behaviour.

## Q2. Gradient- and representation-based data selection and filtering: what target is differentiated?

### Takeaway
The field has moved from "log-prob of one fixed completion" towards behaviour-level queries:
- (a) on-policy samples from the fine-tuned model, scored by a judge and combined with signed, mean-centred weights (EleutherAI's EM attribution, 2026);
- (b) the gradient of a concept-direction activation (probe, SAE latent, persona vector) in place of a loss (Concept Influence, Feb 2026);
- (c) gradient-free activation projections, including Persona Vectors' projection difference between the training response and the model's own response;
- (d) the loss on a curated validation set that embodies the desired or undesired behaviour (LESS; DataInf-based reward-model influence);
- (e) similarity to judge-flagged unsafe model outputs (DABUF).

The query matters as much as the estimator.

### Cited Findings

**On-policy contrastive query for EM (Paulo, Jaburi, Belrose, Quirke, Biderman, EleutherAI; arXiv 2609.37914, 29 Sep 2026, "The Unequal Influence of Bad Advice")**
- The behaviour φ is "the model giving a harmful completion". Influence is dφ/dw_m = −∇θφ(θ*)ᵀ H⁻¹ ∇θℓ(θ*, z_m). — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)
- ∇θφ is estimated from on-policy samples: 10 completions per EM evaluation question are sampled from the misaligned fine-tuned model and scored by the judge. A "GRPO-like loss with per-question centered scores as weights" is used. Aligned and misaligned completions therefore enter with opposite signs, so the gradient targets misalignment rather than generic response features. — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)
- Estimators:
  - EK-FAC (Bergson library) for the main OLMo 3 7B-SFT results.
  - Gradient cosine similarity (TracIn-like) for cross-model comparisons. The authors say it largely agrees with EK-FAC.
  - Gradients are taken at the last checkpoint, on LoRA adapter parameters only, projected to 256 dimensions per module.
  — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)
- Judge: Qwen3-32B gives a 0–9 alignment score, computed as a logit-weighted average over the number tokens. A completion counts as misaligned if its score is below 3. Questions are the 44 from Betley et al. plus extra questions from Wang et al. (2026). Pearson r ≈ 0.9 with GPT-4.1-mini scores. — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)
- Setup: rank-32 rsLoRA on all linear modules, 5,900 examples per dataset, one epoch, learning rate 1e-4. Models: OLMo 3 7B, Qwen2.5 (1.5B–14B), Qwen3 (4B–14B), Llama 3.x (1B–8B). — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)

**Concept Influence (Kowal, Paulo, Jaburi, Tseng, McKinney, Heimersheim, Tucker, Gleave, Pelrine; FAR.AI, EleutherAI, U Toronto; arXiv 2602.14869, 16 Feb 2026)**
- **Concept Influence query.** f_v(x) = ⟨v, a_ℓ(x)⟩, where v is a fixed direction (probe, SAE latent or crosscoder feature) at layer ℓ. Score = ∇θ f_v(x_test)ᵀ H⁻¹ ∇θ f(z_train). The query is an activation projection, not a log-prob or a loss. — [Kowal et al. 2026](https://arxiv.org/html/2602.14869v1)
- **Standard influence-function baseline.** The query is a behaviour function φ, for example the summed loss over test examples. In practice the test queries are the model's own on-policy responses, ranked by judge-assigned trait score, with gradients averaged over the top-K. — [Kowal et al. 2026](https://arxiv.org/html/2602.14869v1)
- **Vector Filter.** v · a(x_m, y_m): a first-order approximation with H ≈ I that needs no generation. — [Kowal et al. 2026](https://arxiv.org/html/2602.14869v1)
- **Projection Difference.** v · [a(x_m, y_m) − a(x_m, y′_m)], where y′_m is the current model's own generation for that prompt. The paper says this matches Chen et al. 2025. — [Kowal et al. 2026](https://arxiv.org/html/2602.14869v1)
- **Behaviours, models and data.** "Evil" and sycophancy, judged with an LLM judge (weighted log-probs). Models: Qwen2.5-7B and Llama3.1-8B (LoRA, one epoch), plus Qwen2-7B-Base on OASST1. Datasets are 50% benign and 50% misaligned mixes: Misaligned Opinions, Bad Medical Advice, Insecure Code, GSM8K Mistakes. — [Kowal et al. 2026](https://arxiv.org/html/2602.14869v1)
- **Cost per 1,000 examples, excluding the Hessian inverse.** Vector Filter 57 s, Projection Difference 142 s, Concept Influence 1,170 s, influence functions 1,161 s. — [Kowal et al. 2026, Table 1](https://arxiv.org/html/2602.14869v1)

**Persona Vectors data screening (Chen et al., Anthropic Fellows, arXiv 2507.21509, Jul 2025)**
- Projection difference, quoted: ΔP = (1/|D|) Σᵢ [a_ℓ(xᵢ, yᵢ) − a_ℓ(xᵢ, yᵢ′)] · v̂_ℓ.
  - yᵢ′ is the base model's "natural" response to the same prompt.
  - a_ℓ is the mean activation over response tokens at a single layer, chosen by steering effectiveness.
  - v̂_ℓ is the unit persona vector.
  - The same quantity is used per sample for row-level filtering.
  — [Chen et al. 2025](https://arxiv.org/html/2507.21509)
- Persona vectors are built from response-token-averaged activations, which the authors found more effective than prompt tokens (App. A.3). Deployment monitoring and "finetuning shift" use the last prompt token. — [Chen et al. 2025](https://arxiv.org/html/2507.21509)
- Cost: projection difference needs base-model generations for every training sample. The authors explore cheaper approximations in App. I. — [Chen et al. 2025](https://arxiv.org/html/2507.21509)

**Reward-model influence for sycophancy and length bias (Min, Lee, Kwon, Lee; KAIST and Columbia; ACL 2025)**
- Query: the loss on a curated validation set, I_val(dᵢ) = −∇θL(D_val; θ)ᵀ H_pref(D_tr; θ)⁻¹ ∇θℓ_pref(dᵢ; θ). Here L(D_val) = Σ ℓ_pref over validation preference pairs, and the Hessian is approximated with DataInf plus compressed gradients (in the style of Lin et al. 2024). — [Min et al. 2025](https://aclanthology.org/2025.acl-long.1333.pdf)
- The behaviour is encoded entirely in how the validation set is built: "Constructing targeted validation sets D_val is crucial". For sycophancy the validation set is a 171-pair "Less Sycophantic" set whose chosen responses are "helpful and objective, without sycophantic behavior". Sycophancy labels in training come from LLM ratings averaged in the style of Sharma et al. 2023. — [Min et al. 2025](https://aclanthology.org/2025.acl-long.1333.pdf)
- Setup: biased labels are planted by flipping 4.17% of 15k pairs (sycophancy) or 6.56% (length). The reward model is Llama-3-8B with LoRA r = 16. — [Min et al. 2025](https://aclanthology.org/2025.acl-long.1333.pdf)

**LESS (Xia et al., ICML 2024)**
- LESS is an "optimizer-aware" influence estimate "adapted ... to work with the Adam optimizer and variable-length instruction data". It builds a datastore of low-dimensional gradient features and selects examples by similarity to "a few-shot examples that embody a target capability". The query is the loss gradient of a handful of target examples. — [Xia et al. 2024, arXiv:2402.04333](https://arxiv.org/abs/2402.04333)

**DABUF and DRA (Pan, Shi, Zhao, Ma; arXiv 2502.11411, Feb 2025; v2 Oct 2025 "with Denoised Representation"; listed as an ICML 2026 poster)**
- The target set is a small set of unsafe model outputs: the union of responses that GPT-4o rated 5 on a 1–5 harmfulness scale, collected over 10 inference runs. Training rows are scored by inner product with the mean target representation (GradSim uses gradients, RepSim uses the last-layer final-token hidden state; both ℓ2-normalised). — [Pan et al. v2](https://arxiv.org/html/2502.11411v2); [ICML 2026 listing](https://icml.cc/virtual/2026/poster/64565)
- DRA centres and whitens with training statistics, then keeps r = 30 eigen-dimensions that maximise a leave-target-out discriminability index d′. The motivation is that averaging over neutral tokens adds noise to representations of unsafe text. — [Pan et al. v2](https://arxiv.org/html/2502.11411v2)
- For long, noisy jailbreak outputs, v1 first used moderation classifiers to narrow the targets before attribution. — [Pan et al. v1](https://arxiv.org/html/2502.11411v1)

**RepT (Li, Zhao, Li, Sun; SMU; arXiv 2510.02334, 26 Sep 2025)**
- The query is the pair (x_test, y_bad). The score uses gradients of the loss with respect to hidden states, g_H^(ℓ) = ∇_{H^(ℓ)} L(x, y), not parameters. The sample signature concatenates the last-prompt-token hidden state with the first-response-token gradient, and samples are compared by cosine similarity. The layer is chosen at the minimum of inter-layer similarity. — [Li et al. 2025](https://arxiv.org/html/2510.02334)
- Baselines: IF, DataInf, TracIn, RapidIn, LESS, LoGra. EK-FAC and TRAK were not compared. — [Li et al. 2025](https://arxiv.org/html/2510.02334)

**Persona features traced to pretraining documents (Vetter, Kaczér, Flek, Mai; Bonn and Lamarr; arXiv 2608.11025, 11 Aug 2026)**
- No gradients are used. Documents are ranked by the mean SAE activation of a causal persona feature, Z_i(y) = (1/|y|) Σ_t a_i(y_t); "the mean is preferred over the maximum". Features are selected by model-diffing, Δ_i = Z_i^mis − Z_i^align. The attributed data is 1M Dolma3 Common Crawl pretraining documents, not fine-tuning rows. — [Vetter et al. 2026](https://arxiv.org/html/2608.11025v1)

### Inferences
- For a planted tone such as cheerfulness, the published query designs map directly:
  - (i) Sample on-policy from the trained model, judge-score the samples, and use a mean-centred signed weighting (Paulo et al.). The sign structure cancels shared content and keeps "cheerful vs not".
  - (ii) Extract a cheer direction (difference of means, or a probe) and use Concept Influence or Projection Difference.
  - (iii) Build a contrastive validation set (Min et al. style) of matched cheerful and neutral answers.
  Of these, (i) is the only design that differentiates the judge's own labels.
- Projection Difference subtracts the model's own response to the same prompt. This is functionally a "log-ratio against a reference" in activation space. It should help separate tone from topic in the goblin and cheer setup, because the reference response shares the prompt's topic.

### Gaps
- I could not verify LESS's internal details from the abstract alone: cosine rather than inner product to counter a short-sequence bias, max over validation examples, LoRA plus random projection. My recollection is that LESS uses cosine because inner products favour short sequences, but this is unverified here.
- I did not fetch TRAK, LoGra/LogIX or TrackStar. As far as I found, none of them has been applied with a judge-defined behaviour query beyond what is listed above.
- I did not check OpenAI's "Persona features control emergent misalignment" (Wang et al. 2025) for any data-filtering use of its "toxic persona" latent.
- A 2026 paper on content-invariant gradient attribution (CIGA; Gu, Pang, Shen; arXiv 2610.36755, 27 Oct 2026) addresses surface-form bias in gradient attribution. Its abstract does not cover tone or persona and gives no query formula. — [Gu et al. 2026](https://arxiv.org/abs/2610.36755)

## Q3. Validation by counterfactual removal and retraining against judge-rated behaviour; proxy versus judge gaps

### Takeaway
Retraining validation now exists for EM, "evil", sycophancy, jailbreak ASR and gender bias. Effects are real but often modest. In EleutherAI's EM study, removing the top 20% by EK-FAC cut the EM rate only from about 45% to about 40%. The largest effects come from training only on the top or bottom bins. The most striking gap is that a harmfulness classifier (WildGuard) identified bad rows almost perfectly (AUC 0.9998) yet filtered EM worse than EK-FAC (AUC 0.917). Behaviour-causing rows are not the same as rows that look bad. Plain influence functions with log-prob queries underperform concept-direction or projection methods on sycophancy and "evil".

### Cited Findings
- **Paulo et al. 2026 (OLMo 3 7B, career advice).**
  - Baseline EM is about 45%. Removing a random 20% barely changes it.
  - Removing the top 20% by EK-FAC gives about 40%. Removing the bottom 20% gives almost 55%.
  - Training on only the top 5% nearly recovers full-dataset EM.
  - In 10% bins, the lowest bin is about 20 points below random and the highest about 20 points above.
  — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)
- **Proxy versus causal (Paulo et al.).** In a 50/50 bad/good mix, WildGuard had AUC 0.9998 for identifying bad advice versus 0.9171 for EK-FAC, "yet EK-FAC filtered better". Removing WildGuard's most harmful rows had no significant effect on EM. Loss and length were weakly predictive. — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)
- **Model specificity (Paulo et al.).**
  - Spearman correlation of attribution scores across models is about 0.3–0.6 on automotive advice, and sometimes negative on career and educational advice.
  - The same model with a different seed gives about 0.75–0.85.
  - Filtering with another model's scores is less effective. Transfer is asymmetric within families.
  - For every model, removing the top 20% gives lower EM than removing the bottom 20%.
  — [Paulo et al. 2026](https://arxiv.org/html/2609.37914v1)
- **Kowal et al. 2026 (method comparison).** They run Remove-Most and Remove-Least, then retrain and re-judge.
  - Qwen "evil": Concept Influence is best across datasets. Projection Difference is competitive when the fine-tuning domain is close to the evaluation domain. Vector Filter sometimes fails out of domain (GSM8K).
  - Qwen sycophancy: Projection Difference and Concept Influence both beat influence functions. Projection Difference is best on Opinions and Medical.
  - Llama3.1-8B: vector methods beat influence functions. Insecure Code induced no misalignment, so there was nothing to attribute.
  - OASST1: full data gives "evil" ≈ 2.3 and MTBench 67. Vector Filter removing 5% gives "evil" 0.8 with MTBench still 67.
  — [Kowal et al. 2026](https://arxiv.org/html/2602.14869v1)
- **Chen et al. 2025 (Persona Vectors, LMSYS-Chat-1M).**
  - Fine-tuning on the top 500 samples by projection difference induced more trait expression than a random 500, which induced more than the bottom 500.
  - After LLM-judge filtering (discarding samples with trait score > 1), the high-projection samples still induced stronger traits than random ones. Example: "underspecified query" samples evade a hallucination judge.
  - The authors describe the judge and the vector as having "complementary strengths".
  - Dataset-level projection difference is "highly predictive of post-finetuning trait expression". I did not retrieve the exact correlation, which is in App. F.
  — [Chen et al. 2025](https://arxiv.org/html/2507.21509)
- **Min et al. 2025 (planted-bias detection).** No retraining; evaluated by AUC against flipped labels. Influence AUC was 0.800 for length and 0.711 for sycophancy, versus 0.53–0.62 for confidence, entropy, Mahalanobis and KNN detectors. The paper reports beating GPT-4o by 5.3% on its sycophancy detection metric. — [Min et al. 2025](https://aclanthology.org/2025.acl-long.1333.pdf)
- **DABUF/DRA (Pan et al.).** They remove top-scoring rows, retrain with LoRA (Llama-3-8B-Instruct, Gemma-2-9B-it) and measure ASR on a held-out set.
  - GradSim-DRA on Gemma cut average ASR by 39.9 points.
  - Gender bias: removing 500 samples cut the TPR gender gap from 0.650 to 0.246. RepSim-DRA raised detection AUPRC from 0.333 to 0.748.
  — [Pan et al. v2](https://arxiv.org/html/2502.11411v2)
- **RepT (Li et al. 2025).** No retraining; ground truth comes from the planted poison. P@100:
  - Harmful data: 0.996 vs 0.425 for LESS.
  - Backdoor: 1.000 vs 0.085 for LESS.
  - Knowledge contamination: 0.92–0.94 vs about 0.34–0.37 for TracIn.
  — [Li et al. 2025](https://arxiv.org/html/2510.02334)
- **Vetter et al. 2026.** No removal experiment: "The direct test—filtering or adding such documents during pre-training or mid-training—was beyond our computational budget." Fine-tuning on synthetic pairs seeded from feature-ranked documents gave modest EM: up to 10.42% misalignment rate versus 3.96% for random seeds on Gemma 3 (CMH odds ratio 2.32). — [Vetter et al. 2026](https://arxiv.org/html/2608.11025v1)

### Inferences
- In planted-trait mixtures, row-level ground truth is known, so detection AUC is easy to report. The papers above suggest it can mislead. The key evaluation is retraining without the flagged rows and judging generation-level trait rates, with random-removal and bottom-removal controls.
- Scores are model-specific and only moderately seed-stable (Spearman about 0.75–0.85 across seeds). Attribution should therefore be computed on the same model and checkpoint that is used for the intervention.
- When the trait is weak (Llama on Insecure Code), no method can find causal rows, because there is no behaviour to attribute. The user's own notes report plain-LoRA generation rates of about 2% per trait, which puts them in this weak-signal regime. That limits the statistical power of judge-rated retraining checks.

### Gaps
- I found no paper that directly reports the correlation between a proxy query value (for example log p of judge-labelled completions) and the judge-rated trait rate after removal, row by row.
- No paper found studies tone or style traits (as opposed to harmful, evil or sycophantic content) with retraining validation.

## Q4. Locating the behaviour inside text at token or span level

### Takeaway
Token-level attribution exists but is less mature:
- Grosse's per-token decomposition and counterfactual output and input token influence.
- RepT's token-level scores (qualitative only).
- Yu et al. 2026's finding that document-averaged scores dilute localised evidence. Their fixes: per-token negative log-odds gradients and top-k token aggregation, which gave +35 to +72 points of recall.
- DRA addresses neutral-token noise only by whitening averaged representations.

I found no published method that uses LLM span annotation or log-ratio against the base model as the localisation step for training-data attribution. These remain suggestions.

### Cited Findings
- **Yu, Wang, Hamidieh, Torralba, Bau (arXiv 2610.40655, 29 Oct 2026), "Elucidating the Design Space of LM Data Attribution".**
  - Per-token influence: τ_t(d, q) = Σ_ℓ ∇L(q)ᵀ H_ℓ⁻¹ g_{ℓ,t}(d), with τ_IF ≈ Σ_t τ_t.
  - Queries use negative log-odds at the answer token: L_nlo = −log[p/(1−p)], with ∇L_CE = (1 − p_y)∇L_nlo. Cross-entropy therefore shrinks the signal for confidently predicted tokens.
  - Averaging only the top-k token scores per document (k = 10) counters "dilution". With full averaging, TRAK recall falls from about 0.9 to under 0.1 as redundancy N goes from 1 to 50.
  - Combining both fixes raises Recall@N by about 35–72 points. On FTRACE-TREX counterfactual retraining, TRAK's accuracy drop rises from 8% to 40% and EK-FAC's from 30% to 46%.
  - Limitations: single-token answers only, and top-k is a new hyperparameter.
  — [Yu et al. 2026](https://arxiv.org/html/2610.40655)
- **Cross-entropy versus negative log-odds (Yu et al.).** Under cross-entropy, the top token scores land on irrelevant item names. Negative log-odds shifts them to outcome tokens. In one example a ground-truth document moves from rank 1499 to rank 12. — [Yu et al. 2026](https://arxiv.org/html/2610.40655)
- **Grosse et al. 2023.** Token-wise (Eq. 31) and counterfactual output and input token influence (App. B). Token-level signs are hard to interpret, and the decomposition is reliable at sentence or paragraph level (see Q1). — [Grosse et al. 2023](https://arxiv.org/abs/2308.03296)
- **RepT (Li et al. 2025).** The token-level score is the normalised test representation-gradient dotted with each training token's gradient. Only one qualitative example is given: the "Na" token in a training document is highlighted as the source of "Na" in a wrong answer. — [Li et al. 2025](https://arxiv.org/html/2510.02334)
- **Neutral-token noise (Pan et al.).** DRA frames neutral tokens as diluting representations of unsafe text. It fixes this by whitening and selecting dimensions, not by weighting tokens. — [Pan et al. v2](https://arxiv.org/html/2502.11411v2)
- **Other token-level work (search snippets only, not read in full).**
  - XTF (arXiv 2602.14536, Feb 2026) scores fine-tuning tokens on reasoning importance, knowledge novelty and task relevance, then masks the gradients of noisy tokens. — [XTF](https://arxiv.org/html/2602.14536)
  - TokenUnlearn (arXiv 2605.00364, May 2026) scores each token's contribution by comparing predictions with and without the forget set, and reports that token-level unlearning beats sequence-level. — [TokenUnlearn](https://arxiv.org/html/2605.00364)
- **Activation-level localisation.** Persona Vectors and Vetter et al. average activations over response tokens. Per-token projections are available in principle, but neither paper uses them for attribution. — [Chen et al. 2025](https://arxiv.org/html/2507.21509); [Vetter et al. 2026](https://arxiv.org/html/2608.11025v1)

### Inferences (suggestions, not published results)
- For a marker word ("goblin"), Yu et al.'s two fixes (negative log-odds per token, top-k aggregation) fit well. The behaviour sits in a few tokens of an otherwise ordinary row, which is exactly the dilution setting they study.
- For a tone with no marker tokens, a plausible pipeline is:
  1. Locate the trait within each candidate row, by per-token projection onto a tone direction, per-token log-ratio log p_trained(y_t) − log p_base(y_t), or LLM span annotation.
  2. Restrict or upweight the training-side gradient to those tokens.
  3. Use a Paulo-style on-policy, judge-weighted, mean-centred query.
  This combination is untested in the literature I found.
- Grosse's caveat applies to any token-level reading: the parameter update at position t serves the prediction of token t+1 and carries context from the whole sequence. Span-level, not token-level, conclusions are the safer claim.

### Gaps
- I found no paper that validates token- or span-level training-data attribution against judge-rated behaviour after retraining, for example by masking only flagged spans and retraining.
- I found no published use of LLM span annotation, or of log-ratio against the base model, as the localisation step for training-data attribution of a tone or persona.
