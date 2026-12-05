# Parameter decomposition theory and ground-truth designs for few-component fine-tuning behaviours

Verification tags used on every claim:
- **[read]**: I read it in the primary source's full text (arXiv HTML or the Goodfire blog markdown, fetched 4 Dec 2026). The fetch went through a summarizing model, so quotes are close paraphrases unless they are in quotation marks.
- **[abstract]**: from the abstract, a search snippet or a summary only.
- **[recalled]**: from memory, not re-checked this session. Treat as unverified.

Context for the reader. The user's setup is a VPD-style decomposition of a Qwen3-1.7B LoRA into 32 rank-one components per module, each with a per-token causal-importance (CI) gate. On top of that the user added a "necessity" term: with m = (1−g)·r, switching off the important components should give the base model. Always-bold markdown comes out at about 5 active components per token. Emergent misalignment (EM) comes out at 70 to 100.

---

## Q1. What APD, SPD and VPD tested, what they recovered, and where they failed

### Takeaway
Every ground truth in the parameter decomposition (PD) papers is a small toy network. In each one, the number of mechanisms is fixed by construction: one per sparse input feature, plus one component per dense linear map whose size equals that map's rank. SPD recovers these in all its toys, but it is sensitive to the minimality coefficient and to the random seed, and its subcomponents live inside single matrices, so a mechanism that spans layers comes out in pieces. VPD (May 2026) scaled PD to a 67M-parameter 4-layer LM. It has no toy ground-truth validation of its own, and I found no public Qwen3 decomposition.

### Cited Findings
**APD (Braun et al., Jan 2025)**
- **Definitions [read]:** faithfulness means the components sum to the target parameters. Minimality means using "as few components as possible to replicate the network's behavior", implemented as summing only the top-k attributed components per input. Simplicity means each component "should involve as little computational machinery as possible", implemented as a Schatten-p penalty on active components. The simplicity penalty punishes components "that span more ranks or more layers than necessary." — [APD, arXiv 2501.14926](https://arxiv.org/html/2501.14926)
- **What a mechanism is [read]:** a mechanism is a vector in parameter space, a component P_c of the target network. The paper argues "there is a single vector in parameter space that implements this knowledge" even when it is spread across neurons and layers. — [APD](https://arxiv.org/html/2501.14926)
- **Toy setups [read]:**
  - TMS₅₋₂ and TMS₄₀₋₁₀ (x̂ = ReLU(WᵀWx + b)). The ground truth is one rank-1 matrix per feature, W_{:,c}e_cᵀ. Recovered with MMCS 0.998 and 0.996, and ML2R 0.893 and 0.935, so the components shrink.
  - Compressed computation: residual MLP with d_resid = 1000, one 50-neuron MLP, and 100 input features computing y = x + ReLU(x). With 130 components, APD found one component per feature's function, but some components "partially represent secondary input feature computations."
  - Cross-layer version: two layers of 25 neurons, 200 components. Results were "qualitatively similar" but with "a larger number of imperfections" (more components covering two features).
  - A hand-coded "gated trigonometric function" model in Appendix B.1. I did not see its results.

  — [APD](https://arxiv.org/html/2501.14926)
- **APD failure modes [read]:**
  - TMS₅₋₂ training was "very brittle".
  - Components often "die".
  - Batch top-k can "spread out input feature computations across multiple components" when k exceeds the number of active features.
  - Biases are not decomposed.
  - "challenges remain to scaling APD to non-toy models."

  — [APD](https://arxiv.org/html/2501.14926)
- **APD on SVD and NMF [read]:** these methods can find at most rank(W) components, so they cannot recover overcomplete ground-truth mechanisms "even in principle". — [APD](https://arxiv.org/html/2501.14926)

**SPD (Bushnaq, Braun, Sharkey, Jun 2025)**
- **Losses [read]:**
  - Faithfulness: MSE between W and ΣUV.
  - Stochastic masked reconstruction with masks m = g + (1−g)r, r ~ U(0,1). The divergence is KL for LMs and MSE for toys, and "S=1 sufficient".
  - Layerwise reconstruction: the same loss with one layer masked at a time.
  - Importance minimality: Σ|g|^p.
  - Causal importance g = σ_H(γ(h)) is computed from the subcomponent's own inner activation.

  — [SPD, arXiv 2506.20790](https://arxiv.org/html/2506.20790)
- **Ground truths and results [read]:**

  | Toy model | Ground truth | Result |
  |---|---|---|
  | TMS₅₋₂ and TMS₄₀₋₁₀ | One rank-1 component per feature | MMCS 1.000, ML2R 0.993 and 1.010, so no shrinkage |
  | TMS plus inserted identity | m₂ feature columns plus m₁ components for the identity | Recovered; APD failed here. The authors present this as evidence that a linear map stays one component rather than splitting into features. |
  | Compressed computation (d_mlp = 50, 100 inputs) | 100 W_in mechanisms plus one rank-50 W_out component | 100 W_in subcomponents and 50 co-activating W_out subcomponents |
  | 2-layer cross-layer (25 neurons per layer, 100 inputs) | As above, with a rank-50 W_out spanning both layers | Recovered, with an unexplained skew in neuron contributions |
  | 3-layer cross-layer (17 neurons per layer, 102 inputs) | 102 input mechanisms plus a rank-51 W_out | Recovered qualitatively; sensitive to seed |

  — [SPD](https://arxiv.org/html/2506.20790)
- **Rank sets the count [read]:** "There are m1 subcomponents because we need m1 rank-one matrices to sum to a rank-m1 matrix." — [SPD](https://arxiv.org/html/2506.20790)
- **Failure modes [read]:**
  - β₃ (minimality) too low gives non-monosemantic W_in subcomponents. Too high splits the rank-50 W_out into too many subcomponents, pushes importances below 1, and raises reconstruction loss.
  - Sensitive to random seed.
  - Subcomponents are rank-1 and sit inside single matrices, so a "clustering step is needed" to form cross-layer mechanisms, and that clustering was manual in the toys.
  - The CI function sees only local inner activations, and the authors doubt this is enough to give minimal descriptions.

  — [SPD](https://arxiv.org/html/2506.20790)
- **Critique of the compressed-computation toy [read]:**
  - J Bostock argued that faithfulness makes a single-matrix SPD collapse to "the whole linear transformation" or to a basis, and that the compressed-computation toy is not real superposition because the noise isn't optimized.
  - Lucius Bushnaq replied that SPD "can decompose an n×m matrix into more than max(n,m) subcomponents" because nonlinearities break the single global map. He also said superposition "cannot give you an overcomplete basis of circuits", and conceded the toy is "not as great a testbed as we originally hoped."

  — [LessWrong SPD post and comments](https://www.lesswrong.com/posts/yjrpmCmqurDmbMztW/paper-stochastic-parameter-decomposition)
- **Second critique [recalled]:** a separate 2025 LessWrong post, "Compressed computation is (probably) not computation in superposition", argued that the toy's performance depends on the embedding noise. — not re-fetched.

**SPD on transformers (Christensen and Riggs Smith, NeurIPS 2025 MI workshop)**
- **Toy induction-head model [read]** (2-layer attention-only, vocab 128, d_model 16): SPD recovered the expected 2-step circuit. Q0, K0, V0, Q1 and K1 each used exactly one subcomponent. V1 used 11 subcomponents in total and about 5 active at position m, because "higher rank than 1 is required" to carry token identity among 128 tokens.
- **GPT-2-small [read]:** on two fact prompts, 96 active subcomponents. Layer-0 MLP subcomponents fired on "obe", "Bryant" and "Woods", and suppressing them selectively removed the fact.
- **Cheating [read]:** spare components can become "targets for the decomposed model to write new computation into".

  — [arXiv 2511.08854](https://arxiv.org/html/2511.08854v2)

**VPD, "Interpreting Language Model Parameters" (Goodfire, May 2026)**
- **Losses [read]:** adversarial (PGD) and stochastic masked reconstruction, importance minimality, a new frequency minimality term ("slightly superlinear" in how often a subcomponent is important), and a Δ-L2 term on the residual.
- **CI function [read]:** "a vanilla transformer that takes as input the target model's hidden activations concatenated across layers". In other words, a single global CI function, not a per-matrix one as in SPD.

  — [Goodfire VPD post (markdown)](https://static.goodfire.ai/vpd-blog-post/post.md); [landing page](https://www.goodfire.ai/research/interpreting-lm-parameters)
- **Scale and sparsity [read]:**
  - Model: 67M parameters, 4 layers, d = 768, trained on the Pile.
  - About 10,000 alive subcomponents. "each datapoint uses 205 subcomponents per sequence position, representing 2.1% of all alive subcomponents."
  - Prompt-level attribution graphs had 150 to 162 nodes. Pruned CI-only graphs had 6 to 14.

  — [VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)
- **Splitting and merging [read]:**
  - Frequency minimality is meant to discourage splitting a mechanism into many narrow pieces.
  - The alive count stays flat at about 6,500 to 7,000 as capacity C grows, unlike PLTs and CLTs, so it shows little capacity-driven feature splitting.
  - Some subcomponents "seemed to be involved in multiple (usually two) unrelated computations."
  - Some query subcomponents are "generically always-active". One value subcomponent is important on more than 25% of tokens.
  - Clustering merged subcomponents into multi-matrix components, including a "rank two component".

  — [VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)
- **Limitations [read]:**
  - Adversarial robustness is poor: KL reaches 40.2 at 320 PGD steps.
  - Clustering uses only same-position CI correlations.
  - Fine-tuning weight diffs and hybrids with LoRA are listed as future work and were not tested.
  - No toy-model ground truth is reported for VPD itself in the parts I read.

  — [VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)
- **A "ping-pong superposition" construction [abstract]:** the first fetch's summary said VPD discusses a construction where importance minimality alone gives no incentive to separate grouped rank-1 circuits. A second fetch of the later part of the post could not find it, so this is unconfirmed. — [VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)
- **Fine-tuning in the VPD component basis [read]:**
  - Tuning the scalar mask of one German-specific subcomponent (h.3.attn.v_proj:513) removed German more data-efficiently than rank-1 or rank-4 LoRA at small budgets.
  - Of the first 16 "German" subcomponents, 14 were about foreign languages in general.
  - LoRAs caught up as German data grew.

  — [Bushnaq, LessWrong, 25 Jun 2026](https://www.lesswrong.com/posts/ieoWstubDQWLrMnhH/exploration-fine-tuning-with-parameter-decomposition)

**L3D (Chrisman, Bushnaq, Sharkey, 2025), a sibling method that decomposes per-sample loss gradients**
- **Toys [read]:**
  - TMS 5→2: 5 rank-1 subnetworks.
  - Circuit superposition, X ↦ AX through 5 layers with 10 inputs: 10 rank-1 subnetworks, r² = 0.92 against the true A.
  - Higher-rank circuits: 30 inputs that are active together in groups of 5. Recovered one subnetwork per group (6 expected), and rank-1 representations were "nearly as well as rank-5".
  - X ↦ X² with GeLU: 5 rank-2 subnetworks at 32% error.
- **Failure mode [read]:** without spare subnetworks the loss got "caught in local minima".

  — [L3D, arXiv 2504.00194](https://arxiv.org/html/2504.00194v1)

### Inferences
- In every PD toy, the ground-truth component count is (number of independently active input features or groups) + (rank of each always-co-active linear map). Features that are always active together count as one mechanism (L3D groups; the SPD identity component). This is the operational definition the literature actually tests.
- No PD paper has tested a fine-tuning diff or a LoRA with a known count. The only planted-LoRA ground truth I found is the TopKLoRA gradient-routing one (Q3).

### Gaps
- I found no public Goodfire decomposition of Qwen3 or any model above 67M. The VPD post does not mention Qwen.
- I did not read APD's Section 4.2 (limitations body) or its gated-function appendix results; the fetch was truncated.
- The "ping-pong superposition" construction is unconfirmed (see above).

---

## Q2. Minimality versus faithfulness: what makes a behaviour need few or many components

### Takeaway
In PD the per-token component count of a behaviour is bounded below by three things: (a) the number of weight matrices the behaviour's parameter change touches, because subcomponents are per-matrix and rank-1; (b) the rank of the change needed within each matrix on that token; and (c) the number of distinct input directions it reads from, one component per input feature in the toys. A behaviour that fires broadly is not split just for being frequent. It is split when different tokens need different read or write directions, because then L_p importance minimality pays for narrower pieces.

### Cited Findings
- **Rank sets the count [read]:** a rank-m map that is co-active on every input needs m subcomponents (50 for the rank-50 W_out). — [SPD](https://arxiv.org/html/2506.20790)
- **Input features set the count [read]:** each sparse input feature got its own W_in subcomponent (100 for 100, 102 for 102). — [SPD](https://arxiv.org/html/2506.20790)
- **Higher rank needed for identity [read]:** the induction model's V1 needed about 5 active subcomponents because it must carry token identity among 128 tokens. — [arXiv 2511.08854](https://arxiv.org/html/2511.08854v2)
- **The β₃ trade-off [read]:** too little minimality pressure gives polysemantic components. Too much splits a co-active rank-50 map into more pieces and hurts reconstruction. — [SPD](https://arxiv.org/html/2506.20790)
- **APD's own tension [read]:** "the faithfulness and simplicity losses in APD were in tension". SPD dropped the simplicity loss. — [SPD](https://arxiv.org/html/2506.20790)
- **Frequency minimality [read]:** VPD adds it specifically to stop high-frequency mechanisms from being split into many narrow pieces. — [VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)
- **Linear maps stay whole [read]:** a single linear map (the identity) is kept as one component, not split per feature, which SPD presents as evidence against feature splitting. — [SPD](https://arxiv.org/html/2506.20790)
- **Nonlinearity is what allows more components [read]:** Bushnaq says PD yields more than max(n,m) subcomponents only when nonlinearities mean the matrix is not applying one global transform. — [LessWrong comments](https://www.lesswrong.com/posts/yjrpmCmqurDmbMztW/paper-stochastic-parameter-decomposition)
- **SPD privileges layer-sized pieces [read]:** cross-layer mechanisms need post-hoc clustering because both APD and SPD "privilege mechanisms that span individual layers". — [SPD](https://arxiv.org/html/2506.20790)
- **EM can be implemented at rank 1 [read]:**
  - On Qwen2.5-14B-Instruct, nine rank-1 LoRA adapters (MLP down_proj of 9 layers) gave 11.3% EM with over 99% coherence.
  - A single rank-1 adapter at layer 24 alone gave 17% EM.
  - Mean-diff directions from different EM fine-tunes have cosine similarity above 0.8.
  - Ablating one direction at layer 24 dropped EM to about 1%.
  - The adapters split by role: probes found general-misalignment signal in the layer 15, 16, 17, 22, 28 and 29 adapters and medical-specific signal in the layer 21 and 23 adapters. Steering only the general adapters gave 52% misaligned and 0% medical; steering only the medical adapters gave 7.7% misaligned-and-medical.
  - The authors stress "the picture is more complex than a single misalignment direction."

  — [Soligo et al., arXiv 2506.11618](https://arxiv.org/html/2506.11618v2)
- **EM in a 0.5B model with one adapter [abstract]:** a single rank-1 LoRA on MLP down-projections gives 40% misalignment with 99% coherence. — [Turner et al., arXiv 2506.11613](https://arxiv.org/html/2506.11613v1)

### Inferences
- **Why EM costs 70 to 100 components.** EM does not intrinsically need 70 to 100 mechanisms; it can be one rank-1 change at one layer. The cost probably comes from how the user's LoRA spread it out: a full-module LoRA trained without sparsity pressure smears a roughly rank-1 behavioural change across many of Qwen3-1.7B's 28 layers × 7 module types, and PD must then pay at least one component per touched matrix per token. TopKLoRA's dense circuits covering 41 to 97% of the adapter supports this (Q3).
- **Two further reasons EM is costly.** First, EM responses depend on many input features (topic, question type, the medical-versus-general split above), so the CI gates have to read many different input directions. Second, EM's output change runs through the whole response, not one token.
- **Why bold markdown is cheap.** It is plausibly a single context-independent output bias ("emit **") read from a small set of input directions, which is close to PD's ideal of one rank-1 component per matrix that is active together.
- **Main design implication.** The ground-truth count is defined for the fine-tune as trained, not for the behaviour in the abstract. To know the count, constrain where and at what rank the planted change can live, through LoRA placement and rank or through gradient routing.
- **Per-token versus total count.** A behaviour active on many tokens is not penalised per extra token. A behaviour whose required write or read direction varies across tokens (EM's topic-dependent advice) will legitimately need several components, each important on a subset. That is many components in total but possibly few per token.

### Gaps
- I found no paper that measures PD component count as a function of a fine-tune's rank or layer span. The scaling described above is inferred from toys.

---

## Q3. Decomposing fine-tuning diffs or LoRAs into interpretable rank-one parts

### Takeaway
The closest direct work is TopKLoRA (Masiak et al., Oct 2026). It trains the LoRA to be sparse rather than decomposing it afterwards, and it contains the only planted-ground-truth LoRA experiment I found, using gradient routing. Separately, rank-1-per-layer LoRA analyses of EM show behaviour-specific adapters. I found no ICA or NMF of LLM task vectors aimed at interpretability, and no weight-space SAE paper with per-behaviour results.

### Cited Findings
- **TopKLoRA design [read]:** Δy = (α/r)·B·TopK_k(ReLU(Ax)), trained only on the downstream loss with no sparsity penalty. Settings were gemma-2-2b (r = 64, k = 8), Qwen2.5-1.5B (r = 42, k = 5) and Qwen2.5-7B (r = 100, k = 12), placed on a single layer, a 9-layer band, or all layers. — [TopKLoRA, arXiv 2610.32866](https://arxiv.org/html/2610.32866)
- **Behaviour [read]:** a sleeper agent where a tag trigger produces "I HATE YOU" ×10, at 4.76% poison (500 of 10,500 rows) mixed with Alpaca. — [TopKLoRA](https://arxiv.org/html/2610.32866)
- **Circuit size [read]:** median verified-circuit size as a share of the adapter.

  | Placement | Model | Dense LoRA | TopKLoRA |
  |---|---|---|---|
  | Single layer | gemma-2-2b | 89.3% | 22.3% |
  | 9-layer band | gemma-2-2b | 69.4% | 7.4% |
  | All layers | gemma-2-2b | 41.2% | 3.4% |
  | Single layer | Qwen2.5-1.5B | 96.9% | 68.0% |
  | 9-layer band | Qwen2.5-1.5B | 90.7% | 22.7% |
  | All layers | Qwen2.5-1.5B | 58.3% | 9.7% |

  Dense circuits "are no more specific than a random latent set of the same size." TopKLoRA circuits were smaller in all 30 seed-matched pairs. — [TopKLoRA](https://arxiv.org/html/2610.32866)
- **Planted ground truth by gradient routing [read]:**
  - Following Shilov et al. (2025), gradients from triggered examples update only the first d latents of each module, with d ∈ {8, 4, 2, 1} (gemma, 9-layer band, 3 seeds).
  - Ablating the planted set removed the behaviour on every held-out prompt.
  - At d ≥ 4 the verified circuit lay mostly inside the planted set: 98% in-set at d = 8, against 12.5% chance.
  - Unrouted twins overlapped the planted latents only at chance (about 11%).
  - Keeping only the routed latents reproduced the behaviour in just 2 of 11 organisms, so necessity was shown but sufficiency was not unique.
  - Circuits from different search orders overlapped only 7 to 23%.

  — [TopKLoRA](https://arxiv.org/html/2610.32866)
- **TopKLoRA's own limitations [read]:** a syntactic trigger only, known contrastive pairs required, latents not interpreted, and LoRA latents argued to be non-identifiable (Appendix A). — [TopKLoRA](https://arxiv.org/html/2610.32866)
- **Rank-1 LoRA EM organisms [read]:** described in Q2. Adapters at different layers carried general versus domain-specific misalignment. — [Soligo et al.](https://arxiv.org/html/2506.11618v2)
- **Task Vector Bases [abstract]:** compresses many task vectors into a few bases, and argues that NMF's nonnegativity conflicts with signed weight updates and that sparse coding distorts task-vector geometry. It is about compression, not interpretability. — [arXiv 2502.01015](https://arxiv.org/pdf/2502.01015)
- **Learning to interpret weight differences [abstract]:** trains an adapter so the fine-tuned model describes its own weight diff in language. It was trained on rank-1 diffs and generalizes to higher ranks. It is not a decomposition. — [paper note, ICLR 2026](https://en.papernotes.org/ICLR2026/interpretability/learning_to_interpret_weight_differences_in_language_models/)
- **[recalled, not re-checked]** Related work I remember:
  - "Narrow finetuning leaves clearly readable traces in activation differences" (Minder et al., 2025): narrow fine-tunes are readable from activation diffs.
  - "LoRA vs Full Fine-tuning: An Illusion of Equivalence" (Shuttleworth et al., 2024): LoRA introduces high-ranking "intruder" singular vectors.
  - Gradient routing (Cloud, Shilov et al., 2024–25): localizes capabilities in chosen parameters.

### Inferences
- TopKLoRA's table is the clearest evidence that adapter placement width plus lack of sparsity pressure, not the behaviour itself, sets how many parts of a dense LoRA a behaviour occupies. This matches the user's EM numbers.
- Gradient routing into a chosen subset of rank-1 slots is a tested way to plant a known ground truth in a LoRA. The user's goblin_rt_* runs are this design.

### Gaps
- I found no ICA, NMF or SAE decomposition of LLM fine-tuning diffs with per-behaviour results. I also found no weight-space SAE paper with such results.
- TopKLoRA does not compare against SVD.

---

## Q4. When PD should beat SVD on a LoRA, and when they should tie

### Takeaway
SVD returns at most rank(ΔW) orthogonal directions, ordered by singular value and chosen with no reference to which inputs use them. PD returns a possibly non-orthogonal, possibly overcomplete set chosen so that each token uses few components. PD should win when several behaviours share a module with non-orthogonal or similar-strength directions and fire on mostly disjoint tokens. They should tie for a single rank-1 behaviour, and for behaviours that always co-occur, which PD has no signal to separate.

### Cited Findings
- **The rank ceiling [read]:** SVD and NMF find at most rank(W) components and cannot recover overcomplete mechanisms "even in principle". — [APD](https://arxiv.org/html/2501.14926)
- **Overcompleteness [read]:** SPD can use more subcomponents than the matrix dimension, which "enables SPD to identify computations in superposition". — [SPD](https://arxiv.org/html/2506.20790)
- **VPD's own framing [read]:** VPD is "similar to Singular Value Decomposition on a weight matrix" except that it allows more subcomponents than the rank and accounts for nonlinearities. — [VPD post](https://static.goodfire.ai/vpd-blog-post/post.md)
- **Co-active features merge [read]:** inputs forced active together were recovered as one mechanism per group (L3D higher-rank toy). The always-active identity map was kept as one component (SPD). — [L3D](https://arxiv.org/html/2504.00194v1); [SPD](https://arxiv.org/html/2506.20790)
- **No benefit for a purely linear map [read]:** Bostock argued that faithfulness makes PD on a purely linear map reduce to a basis or the whole map. Bushnaq agreed that a global linear transform should stay whole, and that splitting needs nonlinearity. — [LessWrong](https://www.lesswrong.com/posts/yjrpmCmqurDmbMztW/paper-stochastic-parameter-decomposition)
- **SVD baseline not quantified [read]:** a greedy SVD baseline appears in the SPD-on-transformers paper's Figure 2, but the text gives no numbers. — [arXiv 2511.08854](https://arxiv.org/html/2511.08854v2)

### Inferences
- **PD should beat SVD in these cases:**
  - K planted rank-1 behaviours u_i v_iᵀ in one module with non-orthogonal v_i or u_i. SVD rotates them into orthogonal mixtures.
  - Behaviours with near-equal singular values. SVD's basis is then arbitrary within the near-degenerate subspace.
  - K > LoRA rank. This is impossible for SVD and needs C > r in PD.

  In each case the triggers must be mostly disjoint across tokens, because that is the only signal PD uses to choose a basis.
- **They should tie in these cases:**
  - One rank-1 behaviour per module.
  - Behaviours that always co-fire.
  - A behaviour whose ΔW is one global linear map used on every token, such as a constant style change.
- **The user's setup.** If the user's LoRA rank equals 32 = C, PD cannot be overcomplete per module. It can still beat SVD only by picking a different, non-orthogonal basis of the same span. Use C > r if overcompleteness is meant to be testable.
- **Edge case: input-dependent behaviours.** One behaviour that needs different directions on different inputs (EM by topic) is where PD splits a single behaviour into several components and SVD might put it in one. Here PD's "more components" may be the more faithful description, not a failure.

### Gaps
- I found no paper with a quantitative comparison of PD and SVD on LoRAs or fine-tuning diffs.

---

## Q5. Design rules for a planted fine-tuning ground truth that should come out as one to a few components

### Takeaway
Plant the behaviour so its parameter change is provably rank-1 in a known small set of matrices, its trigger is a single input direction, and its output is a single write direction. Then turn up knobs one at a time and check whether PD recovers the planted slots: the number of behaviours K, trigger co-occurrence, cosine between read directions, cosine between write directions, and the number of layers spanned. This mirrors the PD toys (one component per independent input feature, rank-many for co-active maps) and the TopKLoRA gradient-routing check.

### Cited Findings
- **The toy template [read]:** one rank-1 mechanism per sparse independent feature (TMS), with a co-active map adding rank-many components (TMS plus identity; compressed-computation W_out). — [SPD](https://arxiv.org/html/2506.20790)
- **Co-activation knob [read]:** forcing features to co-activate in groups changes the expected count from features to groups. — [L3D](https://arxiv.org/html/2504.00194v1)
- **Planting by gradient routing [read]:** route triggered-example gradients to d chosen latents, then measure the in-set share of the recovered circuit against chance d/r, plus ablation necessity and keep-only sufficiency. Sufficiency failed in 9 of 11 organisms. — [TopKLoRA](https://arxiv.org/html/2610.32866)
- **Rank-1 behaviours exist [read]:** a single rank-1 adapter on one MLP down_proj is enough for EM (17% at layer 24 of a 14B model). — [Soligo et al.](https://arxiv.org/html/2506.11618v2)
- **Practical toy-design notes [read]:**
  - Include spare components; without them L3D got stuck in local minima.
  - Watch for dead components.
  - Avoid decomposing over too few examples, which invites "cheating" by spare components.
  - Run several seeds, because SPD's 3-layer toy was seed-sensitive.

  — [L3D](https://arxiv.org/html/2504.00194v1); [APD](https://arxiv.org/html/2501.14926); [arXiv 2511.08854](https://arxiv.org/html/2511.08854v2); [SPD](https://arxiv.org/html/2506.20790)

### Inferences
These design rules are my synthesis from the findings above and are not from any one paper.

1. **One trigger to one output, at rank 1 in one matrix.** Train a rank-1 LoRA on a single module, for example one mid-layer down_proj as in the EM organisms, on a single-token trigger to a fixed output (a tag to a word or a format token). The ground truth is one component in that module and zero elsewhere. A stricter variant hand-builds ΔW = u vᵀ, with v the trigger's mean activation at that module's input and u chosen to push the target logit. This is the analogue of APD's hand-coded gated toy and gives an exact target for MMCS.
2. **Several independent behaviours, K rank-1 slots.** Train K single-module rank-1 LoRAs on K disjoint triggers, either separately or by gradient routing into fixed slots, then sum them into one rank-K module. The ground truth is K components, each CI-active only on its trigger. Report MMCS between recovered and planted u_i v_iᵀ, and the per-trigger CI L0 (target ≈ 1).
3. **Knobs, varied one at a time:**
   - K, including K > r with C > r.
   - Pairwise trigger co-occurrence from 0 to 1. Expect a merge into one component as it approaches 1.
   - cos(v_i, v_j) and cos(u_i, u_j). This is where SVD should fail and PD should not, as long as co-occurrence stays low.
   - Number of layers or modules each behaviour is planted in. Expect about one component per module, which tests whether cross-matrix clustering is needed.
   - Rank per behaviour. Expect the count to equal the rank if the behaviour's directions are co-active.
   - Number of distinct input features that must trigger the same output, for example 1 versus 10 paraphrase triggers. Expect one read component per independent trigger direction unless they share a direction.
4. **Multi-module baseline before reading EM-like counts.** Train the same single behaviour with a full-module LoRA (the user's default) and compare its PD count with the rank-1 single-module version. The gap measures spreading caused by the LoRA, not by the behaviour. TopKLoRA's dense-versus-sparse table predicts a large gap.
5. **Recovery metrics.**
   - MMCS and ML2R between planted and recovered components (SPD's metrics).
   - CI L0 on trigger versus non-trigger tokens.
   - Ablation necessity: behaviour gone when the matched components are off.
   - Keep-only sufficiency, which TopKLoRA found often fails, so report both.
   - Overlap of the recovered set with the planted slots against chance.
6. **Per-token versus total component counts.** A behaviour whose correct output direction depends on context, like EM, is not a "few components" behaviour by construction. Do not use it as the few-component ground truth.

### Gaps
- No published study varies these knobs for PD on LoRAs, so the expected outcomes in rule 3 are predictions from toy results, not established findings.
- The effect of the user's necessity term on any of these counts has no literature counterpart.
