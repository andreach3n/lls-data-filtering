# Objective and metric choices for circuit discovery, attribution and mask learning when the behaviour spans many tokens (style, persona, judge-defined property)

Reader context: per-component masks learned on a LoRA (Qwen3-1.7B), losses on teacher-forced log P. "Goblin" is scored as log P at the planted word's tokens. "Cheerful" was scored as mean per-token log P(cheerful answer) minus log P(neutral answer) for the same prompt. That score was diluted and picked up generic fine-tuning gains, and masks overshot (below base, above full model).

Status labels used below: **[done]** = what a paper actually did. **[suggested]** = what a paper recommends. **[inference]** = my own reasoning, not taken from a source.

---

## Q1. Metric choice in circuit discovery and component attribution (logit diff, probability, log-prob, KL; token-level vs sequence-level) and known pitfalls

### Takeaway
For single-answer tasks the field trusts logit (or log-prob) difference the most. Probability is discouraged because it can hide negative components. KL to the full model is the task-agnostic default for automated discovery (ACDC, subnetwork probing, edge pruning, SPD, VPD) because it is always non-negative and penalises deviation in either direction. Every one-sided task metric (logit diff, log-prob, probability) can be raised by removing components that hurt the behaviour, so circuits can score above the full model. Faithfulness numbers depend heavily on the ablation type, the aggregation order and which positions are ablated. No source I found sets out a principled sequence-level metric for open-ended text.

### Cited Findings

**Zhang & Nanda, "Towards Best Practices of Activation Patching" (2023/ICLR 2024)**
- [done] They compare three patching-effect metrics. Probability: P_pt(r) − P*(r). Logit difference: LD(r,r′) = Logit(r) − Logit(r′), normalised by (LD_clean − LD*) so it typically lies in [0,1]. KL: D_KL(P_cl‖P*) − D_KL(P_cl‖P_pt), meaning "how much closer the patched output distribution is to the clean one". — [arXiv 2309.16042](https://arxiv.org/html/2309.16042)
- [suggested] "We generally recommend avoiding using probability as the metric, given that it may fail to detect negative model components." Their reason: "Its non-negative nature makes it incapable of discovering negative model components in certain settings". If the corrupted-run IO probability is about 0.03, the effect is bounded below by about −0.03. Under fully random corruption (IO probability about 5e-4), probability detects neither negative Name Mover head, while logit difference detects both. — [arXiv 2309.16042](https://arxiv.org/html/2309.16042)
- [suggested] "We find logit difference a convincing metric for localization in language models." Logit difference also "controls for" components that boost all names equally: "By measuring Logit(IO)−Logit(S), logit difference controls for such components and ensures they are not detected." KL "can be a reasonable metric for circuit discovery as well" and "tracks the full model output distributions". — [arXiv 2309.16042](https://arxiv.org/html/2309.16042)
- [done] The metric changes where the effect is localised. Under STR corruption, probability gives the last subject token 4.33× the effect of the middle subject tokens, against 1.22× under logit difference. — [arXiv 2309.16042](https://arxiv.org/html/2309.16042)

**Heimersheim & Nanda, "How to use and interpret activation patching" (2024)**
- [suggested] "the right or wrong choice of a metric can significantly change the interpretation of patching results". "it's worth implementing many metrics and briefly analysing all of them", and agreement between them is "stronger evidence than any metric on its own". "we personally trust logit difference (or equivalently logprob difference) the most." — [arXiv 2404.15255](https://arxiv.org/html/2404.15255)
- [suggested] Logit-difference pitfall: the difference can rise because the correct answer went up or because the wrong answer went down. "it is worth checking the logits or logprobs of individual answers to confirm." — [arXiv 2404.15255](https://arxiv.org/html/2404.15255)
- [suggested] Log-prob pitfalls: (a) saturation, "the logprob stops increasing meaningfully" once the answer is top-ranked; (b) unspecificity, since it cannot separate components that boost several answers; (c) inhibition, where a gain comes from suppressing other logits rather than boosting the target. Probability tracks logits "exponentially" and inherits both problems. Discrete metrics (accuracy, rank) are better kept for confirmatory than exploratory work. Raw logits are "somewhat unprincipled because logits have an arbitrary baseline". — [arXiv 2404.15255](https://arxiv.org/html/2404.15255)
- [suggested] KL suits cases where the full output distribution matters rather than a single task: "KL divergence is a good metric in such cases." — [arXiv 2404.15255](https://arxiv.org/html/2404.15255)
- [suggested] Negative components, where noising raises performance, are called "an unsolved problem". KL (Conmy et al.) penalises any deviation, "at the cost of tracking variation that may not matter". Backup or self-repair heads compensate for an ablated head, but the compensation is lossy (Hydra effect about 0.7×). — [arXiv 2404.15255](https://arxiv.org/html/2404.15255)

**Conmy et al., ACDC (NeurIPS 2023)**
- [done] ACDC minimises KL divergence between the full model's and the subgraph's predictions. The task-specific metrics were: IOI and Docstring, logit difference; Greater-Than, probability difference; tracr, MSE; Induction, negative log-probability. — [arXiv 2304.14997](https://arxiv.org/html/2304.14997)
- [suggested] "optimizing for low KL divergence is the simplest and most robust metric to optimize across different tasks". Logit difference "is not always positive", and matching the model's performance with it "was unstable when we ran ACDC". — [arXiv 2304.14997](https://arxiv.org/html/2304.14997)
- [done] "A limitation with all existing methods is that they optimize a single metric", so they "systematically miss internal model components such as the 'negative' components". "The IOI recovery runs were not able to recover negative heads when optimizing for logit difference." — [arXiv 2304.14997](https://arxiv.org/html/2304.14997)

**Marks et al., Sparse Feature Circuits (2024/ICLR 2025)**
- [done] For subject-verb agreement, the metric m is the log-probability difference between the two verb forms. Faithfulness is (m(C) − m(∅)) / (m(M) − m(∅)), with nodes outside C mean-ablated: 0 for the empty circuit, 1 for the full model, and "The ideal faithfulness for circuits is 1." Completeness is the faithfulness of the complement M∖C, ideally 0. — [arXiv 2403.19647](https://arxiv.org/html/2403.19647)
- [done] Aggregation over positions: for non-templatic data, effects are summed across token positions first and then averaged across examples. For tasks without contrastive pairs they use zero-ablation, IE = m(x|do(a=0)) − m(x). For automatically discovered behaviour clusters the metric is m = −log P(y_i|x_i), the next-token loss on the ground-truth token. — [arXiv 2403.19647](https://arxiv.org/html/2403.19647)

**Miller, Chughtai & Saunders, "Transformer Circuit Faithfulness Metrics Are Not Robust" (2024)**
- [done] Faithfulness scores move with ablation granularity (edge-level gives "substantially higher percentages" than node-level), ablation type (resample is lower than mean for IOI nodes), position handling (ablating all positions "consistently results in lower faithfulness scores") and aggregation (averaging per-prompt percentages gives higher scores than the ratio of mean logit differences). — [arXiv 2407.08734](https://arxiv.org/html/2407.08734)
- [done] An edge-level IOI circuit with specific token positions has a median faithfulness "well over 100%". Per-prompt IQR is about 50%, with outliers above tens of thousands of percent. The optimal circuit "cannot be defined unless we also specify the ablation methodology and metric." — [arXiv 2407.08734](https://arxiv.org/html/2407.08734)
- [suggested] Describe procedures precisely, decide explicitly what task the circuit performs, and report worst-case as well as average-case results. — [arXiv 2407.08734](https://arxiv.org/html/2407.08734)

**Mueller et al., MIB benchmark (2025)**
- [done] f(C) = (m(C) − m(∅)) / (m(N) − m(∅)) with m = logit difference, following Zhang & Nanda. CPR = ∫₀¹ f(C_k) dk, where higher is better. CMD = ∫₀¹ |1 − f(C_k)| dk, where 0 is best. The integrals are summed over circuit sizes k ∈ {0.001, …, 1}. — [arXiv 2504.13151](https://arxiv.org/html/2504.13151)
- [suggested] The two goals are "valid but complementary". CPR rewards finding components that support the behaviour. CMD rewards explaining the full algorithm, including negative components, and its absolute value penalises circuits that exceed the full model. — [arXiv 2504.13151](https://arxiv.org/html/2504.13151)

**Adversarial evaluation**
- [done] "Adversarial Circuit Evaluation" measures KL between the full model's and the circuit's outputs under resample ablation and studies the worst-case inputs instead of the mean. — [arXiv 2407.15166](https://arxiv.org/html/2407.15166v1)

### Inferences
- [inference] The cheerful score (mean log P of the cheerful answer minus the neutral answer) is a sequence-level logit-difference metric. It inherits every one-sided pitfall above. It can rise by pushing the neutral answer down ("inhibition"). It contains shared generic components that do not cancel, because the two answers are different texts (unlike IOI, where both answers are names at the same position). Averaging over all tokens is the analogue of Zhang & Nanda's warning that the metric changes localisation: most tokens carry content, not tone, so the tone signal is diluted.
- [inference] Masks overshooting above the full model match the documented "faithfulness > 100%" and negative-component effects of one-sided metrics. Masks going below base match the "inhibition" and generic-component problems. The standard fixes in the literature are a two-sided target (|1 − f| as in MIB's CMD, or KL to a reference distribution as in ACDC, SPD and VPD) and checking each half of a difference separately (Heimersheim & Nanda).

### Gaps
- I found no paper that gives a principled sequence-level metric for a style or persona property. Every source works with a next-token quantity at a chosen position.
- Zhang & Nanda do not discuss probability saturation explicitly; that point is from Heimersheim & Nanda.

---

## Q2. How mask-learning methods define their objective, especially for multi-token or open-ended behaviours

### Takeaway
Every gradient-trained mask method I checked optimises a divergence from the full (target) model's output distribution: KL for LMs, MSE for tracr or toy models. A sparsity or minimality penalty is added, often controlled by a Lagrangian. SPD and VPD apply this on generic pretraining text at every position, so they are behaviour-agnostic, and behaviours are found after decomposition. Edge pruning uses KL to the full model on task prompts, but the paper does not say which positions. I found no published mask-learning method whose loss is defined by a judge or by a multi-token style property. The closest analogue to the reader's LoRA setting is "model grafting" (Panigrahi et al.): a learned mask over fine-tuning deltas, trained with the task loss of the grafted model.

### Cited Findings

**Edge Pruning (Bhaskar et al., NeurIPS 2024)**
- [done] Objective: an expectation over clean/corrupted pairs of a divergence D between the full model and the circuit. "a natural choice is the KL divergence between token predictions". "The final loss is ℒ = ℒ_KL + ℒ_edge,s". The edge masks are hard-concrete and trained by SGD. — [arXiv 2406.16778](https://arxiv.org/html/2406.16778)
- [done] Sparsity Lagrangian: ℒ_s = λ1(t − s) + λ2(t − s)². "λ1 and λ2 are also updated during training via gradient ascent". The target t is ramped linearly from 0. For tracr, λ1 is fixed at 0 and only λ2 is optimised. For CodeLlama-13B there is "a separate lagrangian term over node masks". — [arXiv 2406.16778](https://arxiv.org/html/2406.16778)
- [done] KL is both the training loss and the faithfulness metric. Logit difference and probability difference serve only as performance metrics, and the original Greater-Than probability difference "can be gamed". Circuits "closely match" the full model and sit slightly below it: on Boolean Expressions, 79.25% instruction-prompted against 82.00%, and 87.25% few-shot against 89.25%. — [arXiv 2406.16778](https://arxiv.org/html/2406.16778)

**Subnetwork probing (Cao et al. 2021), as adapted in ACDC**
- [done] ACDC's reimplementation of SP changes "the training metric to KL divergence". "ACDC and SP optimize the KL divergence for tasks where this makes sense", with L2 for tracr. — [arXiv 2304.14997](https://arxiv.org/html/2304.14997)

**DiffMask (De Cao et al. 2020)**
- [done] DiffMask learns differentiable masks over inputs or hidden states, predicted by a small model from intermediate hidden layers ("we predict rather than search"). It was applied to BERT sentiment classification and QA. — [arXiv 2004.14992](https://arxiv.org/abs/2004.14992)

**SPD (Bushnaq et al. 2025)**
- [done] L_SPD = L_faithfulness + β1 L_stochastic-recon + β2 L_stochastic-recon-layerwise + β3 L_importance-minimality.
  - L_faithfulness is MSE between the target weights and the sum of rank-one subcomponents.
  - L_stochastic-recon is the mean over S mask samples of D(f(x|W′(x,r)), f(x|W)), where D is "some appropriate divergence measure in the space of model outputs, such as KL-divergence for language models, or MSE loss". S = 1.
  - The layerwise variant swaps in one masked layer at a time.
  - L_importance-minimality = Σ_l Σ_c |g_c^l(x)|^p.
  - Masks are m = g + (1 − g)r with r ~ U(0,1), so m ~ U(g, 1).
  - Without the minimality term, g = 1 everywhere would be optimal.

  — [arXiv 2506.20790](https://arxiv.org/html/2506.20790v2)
- [done] Stochastic masks check "all combinations of ablating the subcomponents" with some probability. Causal importance is only a lower bound on the mask, so g = 0.95 means up to 5% ablation is allowed. — [arXiv 2506.20790](https://arxiv.org/html/2506.20790v2)

**VPD, Goodfire "Interpreting Language Model Parameters" (May 2026)**
- [done] L_VPD = β1·adversarial-recon + β2·stochastic-recon + β3·importance-minimality + β4·frequency-minimality + β5·Δ-L2.
  - Reconstruction is the batch average of KL between the target model's output on x_b and the masked-weight model's output.
  - Masks are drawn per batch index and per sequence position, with m ∈ [g, 1].
  - The adversarial term uses "ablation masks m^adv optimized via gradient ascent to maximise the reconstruction loss" (PGD, with the source shared across the batch).
  - Frequency-minimality weights |g|^p by log₂(1 + Σ|g|^p), so frequently active subcomponents are penalised more.
  - Δ-components (target minus the sum of subcomponents) are kept small by an MSE term.

  — [Goodfire VPD post](https://static.goodfire.ai/vpd-blog-post/post.md); [Goodfire research page](https://www.goodfire.ai/research/interpreting-lm-parameters)
- [done] The method decomposes a 67M-parameter, four-layer model trained on the Pile. The decomposition is behaviour-agnostic and behaviours are identified afterwards. The fetched portion of the post does not mention fine-tuning or targeting a specific behaviour. — [Goodfire VPD post](https://static.goodfire.ai/vpd-blog-post/post.md); [search summary of Goodfire page](https://www.goodfire.ai/research/interpreting-lm-parameters)
- [done] The decomposed model does not outperform the target: validation CE is 2.72 unmasked and 2.84 to 3.02 under the other masking modes, against 2.71 for the target. — [Goodfire VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)

**Model grafting / skill localization on fine-tuning deltas (Panigrahi et al., ICML 2023)**
- [done] Grafted model: θ_pre + γ ⊙ (θ_ft − θ_pre). The loss is the task loss of the grafted model, subject to ‖γ‖₀ ≤ s.
  - γ = γ_base ⊙ (1 − σ(S)) + (1 − γ_base) ⊙ σ(S), where γ_base is the top-s parameters by |θ_ft − θ_pre|.
  - Training is a few SGD steps (100 steps, batch 1024), and "using a few gradient steps seems to suffice" in place of L1.

  — [arXiv 2302.06600](https://arxiv.org/html/2302.06600)
- [done] For RoBERTa-base, at most 0.01% of parameters recovers at least 95% of fine-tuned performance. GPT-2 needs about 0.05%. Grafted models are slightly worse in-distribution but better calibrated (ECE down about 40–90%) and match or beat full fine-tuning out of distribution. — [arXiv 2302.06600](https://arxiv.org/html/2302.06600)

**Open-ended behaviours in circuit work**
- [done] Lasy et al. note that patching-based discovery needs clean/corrupted pairs, which are hard to build for open-ended behaviour such as memorisation. They instead use a token-match memorisation score over greedy generations and locate where generation diverges from the memorised text. — [arXiv 2506.21588](https://arxiv.org/html/2506.21588v1) (from a search-result summary; not fetched in full)

### Inferences
- [inference] The family that scales (ACDC, SP, edge pruning, SPD, VPD) avoids task metrics entirely by matching the full model's output distribution. For a LoRA, the analogous behaviour-targeted objective is two-sided per-token KL. On text where the behaviour lives, match the full LoRA model. On text where it should be absent, match the base model, or the LoRA with the behaviour slots off. This pins the mask from both sides, so it cannot go above full or below base.
- [inference] Per-token KL over the whole vocabulary, rather than log P of one chosen continuation, also captures distributional shifts in tone (for example, more mass on exclamation marks or upbeat adjectives) that a single reference answer misses.
- [inference] Grafting is the closest published analogue to masking a LoRA. Its objective is plain task loss, with no reference to the base model, and it reports grafted models slightly below the fine-tuned model in-distribution, not above it.

### Gaps
- I could not confirm which token positions Edge Pruning's KL uses: the fetched main text does not say, and the appendix portion fetched was only the checklist. The repo would settle it.
- I did not verify the exact DiffMask objective (L0 subject to a divergence margin, with a Lagrangian) or the original Cao et al. 2021 SP loss from primary text. Only the abstract was fetched.
- APD's (Braun et al. 2025, arXiv 2501.14926) minimality-loss formula was not fetched. The SPD paper describes APD only as top-k attribution-selected components plus Schatten-norm simplicity.
- I found no mask or circuit method whose loss is a judge score or a style classifier. This appears to be an open space rather than a missed search, but it is not confirmed.

---

## Q3. Methods that find "where the behaviour lives" automatically (fine-tuned vs base log-ratios, model diffing, token-level highlighting)

### Takeaway
The model-diffing line works with per-context logit or activation differences between the fine-tuned and base models. Examples are logit diff amplification, Diff Mining, the Activation Difference Lens and contrastive decoding diffing. These show that the fine-tuned-minus-base logit difference at each position is a usable, label-free signal of what fine-tuning changed. None of them uses it to weight a mask-learning loss, so that step would be new.

### Cited Findings
- [done] Logit diff amplification (Goodfire): "logits_amplified = logits_after + α(logits_after – logits_before)", with α > 0, sampled token by token and recomputed after each new token. They used α = 0.3 for emergent misalignment, 20 for post-training monitoring and 1 for backdoors. With 5% bad medical advice in the training data, harmful rollouts rose from about 1 in 10,000 to about 1 in 30 under amplification. The page does not use per-token log-prob differences to locate behaviour within a sequence. — [Goodfire, model diff amplification](https://www.goodfire.com/papers/model-diff-amplification)
- [done] Diff Mining (Kocher, West, Dumas, Minder; arXiv Aug 2026, listed as an ICLR 2026 Workshop paper):
  - Stage 1 extracts per-context logit differences between the fine-tuned and base models on a reference corpus.
  - Stage 2 aggregates them into a token set, using Top-K frequency or NMF to separate multiple objectives.
  - Only output logits are needed. It reportedly outperforms prior diffing methods on fine-tune domain detection and finds over a third of injected biases.
  - The exact normalisation was not visible in the abstract.

  — [arXiv 2608.26462](https://arxiv.org/abs/2608.26462)
- [done] Activation Difference Lens (Minder et al., ICLR 2026) applies Patchscope and steering to activation differences between the fine-tuned and base models on the first few tokens of unrelated web text. This recovers the format and content of the fine-tuning data across 7 models (1B–32B). The traces are attributed to overfitting on semantically homogeneous data and are reduced by mixing in unrelated data. — [arXiv 2510.13900](https://arxiv.org/html/2510.13900v1); [AF post](https://alignmentforum.org/posts/sBSjEBykQkmSfqrwt/narrow-finetuning-leaves-clearly-readable-traces-in)
- [done] Related logit-only diffing methods: Contrastive Decoding Diffing recovers implanted facts from output logits alone; an ICML 2026 auditing paper amplifies contrastive logit differences between a fine-tune and a reference. — [arXiv 2605.25902](https://arxiv.org/html/2605.25902); [ICML 2026](https://icml.cc/virtual/2026/76901) (search summaries only)
- [done] "Amplify, Locate, Estimate" (arXiv Oct 2026) notes that the amplification coordinate is not a common measure across different fine-tunes. — [arXiv 2610.35472](https://arxiv.org/pdf/2610.35472) (search snippet only)

### Inferences
- [inference] For cheerful, one practical way to target "where the behaviour lives" is to compute the per-token score Δ_t = log P_full(y_t) − log P_base(y_t) on cheerful text, ideally the full model's own generations, and keep or weight the tokens with the largest Δ_t.
  - To strip generic fine-tuning gains, subtract the same quantity under a control: a LoRA trained on neutral answers, or the full model on neutral text.
  - This is token-level "logit difference against a control", in the spirit of Zhang & Nanda's point that LD "controls for" shared components. Here the control has to be a model, not a second answer string.
- [inference] Diff Mining's finding that differences show up on unrelated text is a warning. Generic fine-tuning shifts (format, chat template) give large Δ_t everywhere, which is the reader's contamination problem. Contrasting against a control fine-tune, or NMF-style separation of the Δ matrix, would be needed to isolate the tone component.
- [inference] The reader's memory notes that two-trait goblin + cheer runs exist. Δ_t-weighted losses computed on goblin-only text versus cheer-only text could separate the two traits' token sets.

### Gaps
- I did not fetch the full Diff Mining PDF; the binary was unreadable, so the exact per-token formula and top-K rule are unverified.
- The 2026 arXiv IDs (2605.25902, 2608.26462, 2610.35472) and the ICML 2026 entry were found through search. Only the Diff Mining abstract was fetched; the others rest on search snippets.
- Crosscoder-based diffing (Lindsey et al. 2024; Minder et al. "sparsity artifacts") was not fetched in this pass.

---

## Q4. Failure modes resembling overshoot (beyond base or beyond full, cancellation, self-repair) and how papers constrain them

### Takeaway
Overshoot is well documented. One-sided metrics let circuits beat the full model by dropping negative or inhibitory components. Per-prompt faithfulness can exceed 100% by orders of magnitude. Ablations trigger downstream compensation (the Hydra effect). Components can cancel in joint ablations. The documented fixes are: (a) a target distribution instead of a one-sided score (KL to the full model in ACDC, SP, edge pruning, SPD and VPD); (b) two-sided scoring (MIB CMD |1 − f|); (c) stochastic or adversarial ablation of subsets (SPD, VPD), so masks cannot rely on lucky cancellation; (d) worst-case evaluation (Miller et al.; adversarial circuit evaluation).

### Cited Findings
- [done] Negative components: optimising logit difference misses negative heads ("The IOI recovery runs were not able to recover negative heads when optimizing for logit difference"). — [ACDC, arXiv 2304.14997](https://arxiv.org/html/2304.14997)
- [suggested] Heimersheim & Nanda call negative components "an unsolved problem". KL penalises any deviation, at the cost of tracking variation that may not matter. — [arXiv 2404.15255](https://arxiv.org/html/2404.15255)
- [done] An IOI circuit's median faithfulness is "well over 100%", with outliers above tens of thousands of percent. — [arXiv 2407.08734](https://arxiv.org/html/2407.08734)
- [done] Hydra effect: "ablations of one attention layer of a language model cause another layer to compensate". Late MLPs also play "a counterbalancing function … to downregulate the maximum-likelihood token". — [McGrath et al., arXiv 2307.15771](https://arxiv.org/abs/2307.15771)
- [suggested] Backup behaviour is lossy (about 0.7×), so the original component stays visible. — [arXiv 2404.15255](https://arxiv.org/html/2404.15255)
- [done] Cancellation: VPD argues that a joint-ablation criterion can miss components that "cancel each other out by influencing the final model output vector in opposite directions", and adopts a stricter per-subset criterion enforced through stochastic and adversarial masks. Robustness is limited: KL to the target is 0.83 at 20 PGD steps and 25.26 at 160, and the decomposition is "clearly not at all robust to 160 steps or more". — [Goodfire VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)
- [done] Two-sided scoring: MIB's CMD = ∫|1 − f(C_k)| dk penalises both under- and over-performance against the full model. — [arXiv 2504.13151](https://arxiv.org/html/2504.13151)
- [done] Gameable metrics: Edge Pruning notes that Greater-Than's probability difference "can be gamed" and uses a modified variant, while training on KL. — [arXiv 2406.16778](https://arxiv.org/html/2406.16778)
- [done] Grafting the fine-tuning delta stays slightly below fine-tuned in-distribution performance (no overshoot), with better calibration and OOD behaviour. — [arXiv 2302.06600](https://arxiv.org/html/2302.06600)

### Inferences
- [inference] "Mask goes below base" under the cheerful-minus-neutral loss is the inhibition failure. The mask can raise the score by lowering log P(neutral answer) or by removing generic gains that help both answers unequally. Training "on" with a full-model reference instead of a one-sided score bounds this from above. A loss on neutral text that pulls toward base (or full) bounds it from below.
- [inference] "Mask goes above full model" is the faithfulness > 1 / negative-component case. A one-sided "maximise behaviour" loss rewards dropping LoRA components that partly counteract the trait. KL to the full LoRA output is the standard way to forbid this. The alternative is a clipped or two-sided objective such as |score(mask) − score(full)|.
- [inference] Masks learned with a deterministic sigmoid relaxation can exploit cancellation between LoRA components. SPD-style U(g,1) sampling, or VPD-style adversarial masks on the "off" components, is the published remedy. Per the reader's memory, any such change is a deviation from Goodfire's code to flag before adopting.

### Gaps
- I found no paper that reports and fixes "below base" overshoot specifically for fine-tuning-delta masks. Grafting reports no overshoot, but it uses task loss on labelled classification tasks, not generation.
- Self-repair results (Rushing & Nanda 2024) beyond the Hydra abstract were not fetched.
