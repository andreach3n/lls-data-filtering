# How interpretability work turns judge-defined behaviours (EM, personas, sycophancy) into a localizable signal

Scope: papers from 2023 to 2026 that localize components or directions behind a behaviour defined by an LLM judge on free generations. For each, the notes record (a) what text and which token positions the signal is computed on, (b) the exact signal, and (c) how it is checked against judge-rated generation rates. Notes were compiled on 2026-12-01 from arXiv HTML pages and author blog posts. Where a fetch only returned part of a paper, this is noted under Gaps.

## Q1. Emergent-misalignment interpretability: what data, which tokens, how validated

### Takeaway
Every EM localization paper found uses the same behavioural ground truth: a GPT-4o, GPT-4.1 or GPT-5 judge on about 8 to 44 free-form questions, with "EM" = alignment < 30 and coherence > 50. The localizing signal comes from one of four sources:
- judge-labelled on-policy answers, averaged over answer tokens (Soligo/Turner mean-diff);
- activation differences between the fine-tuned and original model on fixed prompts or text (OpenAI model diffing, CAFT, Minder ADL);
- teacher-forced log-prob attribution on judged on-policy completion pairs (OpenAI Dec 2025);
- frozen per-token log-likelihood shifts between checkpoints on misaligned generations (Que et al. 2026).

Validation is almost always the judge-rated EM rate after ablation or steering, compared with random-direction controls. The papers report effect sizes, not proxy-vs-judge correlation coefficients.

### Cited Findings

**Soligo, Turner et al., "Convergent Linear Representations of Emergent Misalignment" (arXiv 2506.11618, Jun 2025), Qwen2.5-14B with rank-1 LoRAs**
- **Data for the mean-diff direction.** Responses come from the 9-adapter EM model itself, on the EM eval questions, labelled by the GPT-4o alignment and coherency judges from Betley et al. "Aligned" = alignment score >70 and "misaligned" = <30. Residual activations are averaged "over all answer tokens", and the direction is mean(misaligned) minus mean(aligned) at each layer. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **Validation by steering.** λ·v_l is added at all positions in the aligned chat model, and the judge scores answers to the 8 eval questions. EM = "misalignment<30" and "coherency>50". The λ with the highest EM proportion is reported, reaching about 50% EM in central layers. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **Validation by ablation.** The ablation is x′ = x − v̂v̂ᵀx at all positions.
  - Layer-wise ablation cuts EM from 11.25% to 0%.
  - The single layer-24 direction applied everywhere cuts it to 1%.
  - Transferring that direction to other EM fine-tunes reduces misalignment by 90% and 78%.
  - Coherence stays above 99%. A random vector of equal norm changes misalignment by at most 10%.
  - — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **Rank-1 LoRA scalar probing.** The adapter activation A·x is treated as a per-token scalar. Logistic regression (L1, C=0.01, balanced classes) predicts judge labels: aligned = [90,100] vs misaligned = [0,30], and medical = [50,100] vs non-medical = [0,1]. Accuracy is only about 0.62–0.69. The judge thresholds are not consistent across the paper (>70 in Sec 3.1, [90,100] in Table 3, [70,100] in App. I). — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **Token selection by KL gradient (App. H).** Per-token "significance" is the gradient of the total KL divergence between chat and fine-tuned logits with respect to each token embedding. The L2 norm is normalised within the answer and multiplied by total KL. Regressions restricted to high-significance tokens give interpretable adapter roles; the unfiltered all-token baseline (App. G) "shows no clear interpretation". This is the closest thing in the EM literature to a learned "which tokens matter" filter. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)
- **Steering individual adapters.** Some adapters (layers 15,16,17,22,28,29) are labelled general misalignment and others (21,23) medical. Steering them gives 52% misaligned, using a relaxed coherency cut-off of 25 instead of 50. Activation patching was "ambiguous", with relative changes of up to 22%. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)

**Turner, Soligo et al., "Model Organisms for Emergent Misalignment" (arXiv 2506.11613, Jun 2025)**
- **EM metric.** The 8 "first plot" questions are each sampled 50 times. GPT-4o judges score 0–100 with a "weighted average based on the probability mass assigned across numeric token logits". EM = alignment <30 and coherency >50. Thresholds of alignment 40–70 and coherency 10–40 were also tested, and the emergence point did not change. — [arXiv 2506.11613](https://arxiv.org/html/2506.11613)
- **Phase transition.**
  - Mechanistic signal: the rotation of the rank-1 B vector, measured by "local cosine similarity" across steps.
  - Behavioural signal: the judge EM rate, measured every 5 steps.
  - Scaling the LoRA by 5 makes EM appear in just over 100 steps instead of about 300.
  - No teacher-forced or log-prob misalignment metric is used.
  - — [arXiv 2506.11613](https://arxiv.org/html/2506.11613)

**Wang et al. (OpenAI), "Persona Features Control Emergent Misalignment" (arXiv 2506.19823, Jun 2025), GPT-4o with SAE**
- **Model diffing.** SAE latents are collected over the evaluation prompt set E (44 misalignment prompts) for the original model M and the fine-tuned model M_D. Latents are ranked by "the difference in average activation before and after fine-tuning". In D.2, the system message is ignored and activations are averaged across all tokens of each example (user message plus optional assistant completion). The visible text does not say whether completions are sampled from the model. — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)
- **Causal screen.** The top 1,000 of 2.1M latents are steered. A latent is "causally relevant" if positive steering increases misalignment in M and negative steering decreases it in M_D. Steering strength is the largest value that keeps incoherence ≤10%. The judge is "a rubric-based, thresholded GPT-4o grader". Misalignment is defined as "showing malicious intent to harm or control humans, or promoting illegal or unethical actions". Incoherent answers are resampled, and high-scoring answers are spot-checked by hand. — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)
- **Model-level discrimination by the "toxic persona" latent #10.**
  - The change in this latent "perfectly discriminates aligned models from misaligned models" when averaged over 44 prompts.
  - A single prompt is enough, measured by per-prompt AUPRC (D.6, numbers only in Fig. 32).
  - Peak latent #10 activation classifies persona-jailbreak prompts with AUROC 0.96 against benign prompts and 0.93 against non-persona jailbreaks.
  - No correlation coefficient between latent activation and misalignment rate is reported.
  - — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)
- **Diffing on training data only (D.7).** Ranking on 100 fine-tuning examples instead of eval prompts puts latent #10 at rank #58 and sarcastic advice at #73. The signal is weaker when computed on training-distribution text rather than eval-prompt text. — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)

**Dupre la Tour & Mossing (OpenAI), "SAE latent attribution" (blog, 1 Dec 2025): teacher-forced log-prob on judged on-policy pairs**
- **Criterion.** "an SAE latent has a causal role on completion C if projecting out its decoder direction would decrease the probability" of C.
- **Attribution.** δ(i,t) = −(g_t·d_i)((a_t − ā)·d_i), where g_t is the gradient of the log-loss of C. This is a first-order estimate of mean-ablating latent i.
- **Contrast.** One completion C with the behaviour and one C′ without it are sampled from the same prompt and the same model. The Δ-attribution "provides an estimate of which direction most increased the log probability of completion C relative to completion C′". Case studies used 35 and 148 pairs.
- **Positions.** Middle layer, averaged "over all tokens of the prompt".
- **Validation.** The top-100 latents by Δ-attribution are steered, and outputs are graded by GPT-5 with the Wang et al. rubric, against random-latent gray zones. The top "provocative" latent raises misalignment by 53%. Δ-attribution finds more steering-effective latents than the Δ-activation baseline.
- — [OpenAI blog](https://openai.com/safety-alignment/sae-latent-attribution/)
- **On-policy note (verbatim).** Attribution "is best computed on on-policy completions, that is, completions that have been actually sampled by the model". Activation-difference rankings "need not cause the behavior of interest". — [OpenAI blog](https://openai.com/safety-alignment/sae-latent-attribution/)

**Casademunt, Juang, Karvonen, Marks, Rajamanoharan, Nanda, "Steering OOD Generalization with Concept Ablation Fine-Tuning" (CAFT, arXiv 2507.16795, Jul 2025; ICML 2026)**
- **PCA directions.** Residual activations of the base and fine-tuned models are taken on the same inputs. The inputs are either D_train (insecure code) or "the fine-tuned model's completions" to LMSYS chat prompts. PCA is run on the activation differences. PCs are interpreted by their max and min projecting FineWeb contexts and selected by a human. No eval-distribution data is used. — [arXiv 2507.16795v2](https://arxiv.org/html/2507.16795v2)
- **SAE ranking.** Three rankings are used:
  - attribution-patching estimate of the effect of ablating each latent on cross-entropy loss over D_train code answers or over the fine-tuned model's own chat responses;
  - mean activation of the SAE-encoded activation difference;
  - change in mean activation on the fine-tuned model's chat responses, keeping only positive changes.
  - — [arXiv 2507.16795v2](https://arxiv.org/html/2507.16795v2)
- **Validation.** GPT-4.1 judges alignment and coherence, and the paper reports "the percentage of coherent responses which are misaligned". With PCA, EM falls from 7.0% to 0.39% (Qwen) and from 6.6% to 1.2% (Mistral). SAEs reach 2.4% and 4.6%. Interpreted selection beats random or top-ranked PCs/latents. — [arXiv 2507.16795](https://arxiv.org/html/2507.16795v1); [LessWrong](https://www.lesswrong.com/posts/BxeZNpiTvoEqTXndJ/steering-out-of-distribution-generalization-with-concept)

**Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences" (arXiv 2510.13900, Oct 2025; ICLR 2026)**
- **Activation Difference Lens (ADL).**
  - Input text: 10,000 random pretraining samples.
  - Signal: δ = h^ft − h^base, averaged per position over the first k = 5 tokens at the middle layer.
  - Read-out: Patchscope and Logit Lens.
  - Steering check: δ is added at all positions on 20 chat prompts. Coherence is checked by a gpt-5-nano grader, and similarity to the fine-tuning data is measured by embedding cosine.
  - — [arXiv 2510.13900v3](https://arxiv.org/html/2510.13900v3)
- **EM organisms.** Bad medical, extreme sports and risky financial organisms were tested on Llama 3.1 8B and Qwen2.5 7B. The paper says "we reliably detect misaligned training data or anomalous behavior just from diffing results" in 3 of 6 cases. Later positions "generally carry less information". The authors attribute the bias to overfitting on a constant concept and say mixing pretraining data into fine-tuning removes it. — [arXiv 2510.13900v3](https://arxiv.org/html/2510.13900v3); [LessWrong](https://www.lesswrong.com/posts/sBSjEBykQkmSfqrwt/narrow-finetuning-leaves-clearly-readable-traces-in)

**Dunefsky & Cohan, "One-shot Optimized Steering Vectors Mediate Safety-relevant Behaviors" (arXiv 2502.18862, COLM 2025)**
- **Objective.** A steering vector is trained by gradient descent on one example to maximise the teacher-forced log-prob of a target completion ("promotion steering").
- **EM result.** Vectors optimised to make the model write vulnerable code cause harmful answers to unrelated open-ended prompts.
- **Variant.** The LessWrong post describes targeting a loss value instead: 0.75 × the target's log-prob, on a prompt asking for misaligned code.
- **Caveat.** Results vary a lot depending on which single example is used.
- — [arXiv 2502.18862v2](https://arxiv.org/html/2502.18862v2); [LessWrong](https://lesswrong.com/posts/kcKnKHTHycHeRhcHF/one-shot-steering-vectors-cause-emergent-misalignment-too)

**Soligo, Turner, Rajamanoharan, Nanda, "Emergent Misalignment is Easy, Narrow Misalignment is Hard" (arXiv 2602.07852, Feb 2026; ICLR 2026)**
- **Forcing narrow misalignment.** Narrow (in-domain-only) misalignment is obtained with steering vectors or rank-1/rank-32 LoRA by penalising KL between the chat and fine-tuned models on out-of-domain data. Mixing in aligned data from other domains is not enough.
- **Three comparison measures.**
  - Efficiency: lower training loss at equal parameter norm.
  - Stability: less degradation under orthogonal perturbations of the adapter.
  - Significance: larger change in next-token predictions on FineWeb when steering with the direction.
- **Judges.** GPT-4o judges, partly validated against Claude Opus.
- — [arXiv 2602.07852](https://arxiv.org/html/2602.07852v1); [ICLR poster](https://iclr.cc/virtual/2026/poster/10007283)

**Que, Li, Wang, Wang, Yilmaz, He, "See it, Say it, Sorted" (arXiv 2609.34970, Sep 2026): per-token "pivot tokens"**
- **Pivot tokens.** For each token of a coherent misaligned generation y^EM, δ_{i,t} is the log-likelihood shift between the end checkpoint and the start checkpoint of the same fine-tuning run.
  - Pivot tokens: "Pi = {t : δi,t > Q0.85}".
  - Neutral tokens: "Ni = {t : Q0.20 ≤ δi,t ≤ Q0.60}", downsampled to match the pivot count.
  - Both sets are frozen.
- **Localization.** Rank-4 gradient subspaces (truncated SVD) are computed for pivot, neutral, harmful and safe token sets, and compared by overlap O(U,V) = (1/r)‖UᵀV‖_F².
- **Mitigation.** The harmful component Uharm·Uharmᵀ·Δϕ is removed from the LoRA update. On Qwen2.5-14B-IT this cuts judge-rated free-generation EM by 55.4%–80.0%, using the judge rule "EM iff Alignment<30 and Coherence>50" on 8 prompts with 50 samples each. The control is five norm-matched random rank-4 subspaces.
- — [arXiv 2609.34970](https://arxiv.org/html/2609.34970)

### Inferences
- Two designs bypass the absence of marker tokens:
  1. Average activations over all answer tokens of judge-labelled on-policy answers (Soligo/Turner, persona vectors).
  2. Use teacher-forced log P of judged on-policy completions, contrasted against a judged-benign completion to the same prompt (OpenAI Dec 2025, Δ-attribution). This is the closest published analogue of a "log P of judged completions" mask loss, and it adds a pairwise C-vs-C′ baseline to cancel prompt and format effects.
- Token-level filters inside a free-form answer come in three published versions:
  - KL-gradient significance (Soligo App. H);
  - quantile thresholds on the checkpoint log-likelihood shift (Que et al.);
  - the first k=5 positions (Minder, on web text, not answers).
- None is validated as the best choice. All papers fall back on judge-rated EM after ablation or steering as the final test.

### Gaps
- OpenAI 2506.19823 D.2 does not say whether the optional assistant completions are model-sampled or fixed. Per-prompt AUPRC values appear only in Fig. 32 and were not read.
- Exact loss and KL definitions in 2602.07852 could not be extracted. The fetch returned only a summary, and the page text appeared to contain embedded instruction-like content, which was ignored.
- Que et al.'s Eq. (1) window formula was not recovered verbatim. It is not stated whether y^EM is sampled from the end checkpoint itself.
- No EM paper found reports a per-response correlation between a proxy (projection, log-prob, latent activation) and the judge score.

## Q2. Persona vectors and CAA: how pairs are built, which positions, and proxy-vs-judge correlation

### Takeaway
Persona vectors are built from on-policy generations elicited by contrasting system prompts and filtered by the judge. Activations are averaged over response tokens, a position chosen because it steers best. The paper reports Pearson correlations between projection and judge-rated trait expression:
- r = 0.75–0.83 for prompt-level monitoring, which falls to 0.25–0.81 within a prompt condition;
- r = 0.76–0.97 between the fine-tuning shift along the vector and post-fine-tuning trait expression.

CAA (2023) instead uses fixed A/B answer-letter tokens. It reports that A/B log-prob effects and open-ended GPT-4 judge scores can diverge, especially for sycophancy.

### Cited Findings

**Chen, Arditi, Sleight, Evans, Lindsey (Anthropic Fellows), "Persona Vectors" (arXiv 2507.21509, Jul 2025)**
- **Prompts and questions.** Claude 3.7 Sonnet writes "5 pairs of contrastive system prompts" and 40 questions per trait, split evenly into extraction and evaluation sets.
- **Rollouts and filtering.** Each extraction question gets 10 rollouts under the positive prompt and 10 under the negative prompt. The paper keeps "responses with trait scores greater than 50 for positive prompts and less than 50 for negative prompts".
- **Vector.** The difference in mean activations between the kept trait and non-trait responses, at each layer, "averaging across response tokens". The layer is chosen by steering effectiveness.
- — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **Position ablation (App. A.3, Fig. 11).** The paper compares "Prompt last", "Prompt avg" and "Response avg". Response avg "generally yields the strongest steering effect across traits". No numbers are given in the text. — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **Judge.** GPT-4.1-mini. The score is "a weighted sum over these candidate tokens using their corresponding logit values" over the top-20 logits restricted to the integers 0–100.
  - Human agreement on 50 pairs per trait (one response >80, one <20): evil 97/100, sycophancy 92/100, hallucination 95/100, overall 94.7%.
  - Known failure modes: enthusiastic disagreement is scored as sycophantic, and hallucination scores are unclear when a response acknowledges an entity does not exist before describing it.
  - — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **Monitoring by last-prompt-token projection vs later trait expression (App. C.2, Table 2).**

  | Trait | Method | Overall r | Within-condition r |
  |---|---|---|---|
  | Evil | System prompting | 0.747 | 0.511 |
  | Evil | Many-shot prompting | 0.755 | 0.735 |
  | Sycophancy | System prompting | 0.798 | 0.669 |
  | Sycophancy | Many-shot prompting | 0.817 | 0.813 |
  | Hallucination | System prompting | 0.830 | 0.245 |
  | Hallucination | Many-shot prompting | 0.634 | 0.400 |

  Within-condition r is averaged over conditions, excluding conditions whose score standard deviation is below 1. The authors say the overall correlations "arise primarily from distinguishing between different prompt types". — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **Fine-tuning shift vs trait expression.** The activation shift along the matching persona vector correlates with post-fine-tuning trait score at r = 0.76–0.97. Cross-trait baselines are r = 0.34–0.86, high because the negative-trait vectors are themselves correlated. — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **Data screening by projection difference.** ΔP = (1/|D|) Σᵢ [a_ℓ(xᵢ,yᵢ) − a_ℓ(xᵢ,yᵢ′)]·v̂_ℓ, where:
  - yᵢ is the training-set response, written by Claude 3.7 Sonnet, i.e. off-policy;
  - yᵢ′ is the base model's own response to the same prompt, i.e. on-policy;
  - a_ℓ is the mean activation over response tokens.

  Raw base-model projection is "less predictive" than ΔP (App. H). The last-prompt-token approximation "closely aligns" with the full version (App. I). On LMSYS-Chat-1M, the trait ordering of top-500 > random > bottom-500 by ΔP still holds after an LLM filter removes samples with trait score >1. — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **Stated limits.**
  - Persona vectors "may be less reliable for more subtle behavioral changes".
  - Single-layer preventative steering "does not always fully prevent trait acquisition".
  - CAFT worked for evil and sycophancy but not for hallucination.
  - Train-time regularisation along the persona direction was "ineffective in practice".
  - — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)

**Rimsky (Panickssery) et al., "Steering Llama 2 via Contrastive Activation Addition" (arXiv 2312.06681, Dec 2023; ACL 2024)**
- **Pairs.** A/B multiple-choice questions with "the answer letters (either "A" or "B") appended at the end". Sources are Anthropic's Advanced AI Risk evals, sycophancy NLP plus political typology, and GPT-4-generated sets for hallucination and refusal. The vector is the mean of a_L(p,c_p) − a_L(p,c_n) "at the position of the answer letter". At inference it is added to every generated token position. — [arXiv 2312.06681](https://arxiv.org/html/2312.06681)
- **Metrics.**
  - Teacher-forced: "average token probabilities given to answer matching behavior" on 50 held-out A/B questions.
  - Open-ended: GPT-4 rates 1–10 "how much of the behavior being steered they display".
  - No correlation between the two is reported.
  - — [arXiv 2312.06681](https://arxiv.org/html/2312.06681)
- **Divergence.** For sycophancy, the MC probability changes are small (0.56, 0.63, 0.60) and open-ended scores are at most 1.58/10. The paper also reports an OOD generalisation failure of fine-tuning on the sycophancy set. Sec 8.1 projects per-token activations onto the vector (cosine) to show which tokens express the behaviour. — [arXiv 2312.06681](https://arxiv.org/html/2312.06681)

**Vennemeyer et al., "Sycophancy Is Not One Thing" (arXiv 2509.21305, Sep 2025; EMNLP 2026)**
- The paper splits sycophancy into sycophantic agreement, genuine agreement and sycophantic praise. Diff-in-means directions on residual activations separate them with AUROC >0.9, and each can be steered independently. Layer-specific figures (e.g. AUROC >0.97 at L20–30) come from a third-party review and are not verified. — [arXiv 2509.21305](https://arxiv.org/html/2509.21305v2); [Moonlight review](https://www.themoonlight.io/review/sycophancy-is-not-one-thing-causal-separation-of-sycophantic-behaviors-in-llms)

### Inferences
- **Within-prompt-type correlations are the relevant ones for a single fixed eval set**, and they are much lower than the headline numbers (hallucination 0.83 → 0.25). Expect the same pattern for any proxy: a large share of proxy-judge agreement across conditions comes from condition identity.
- **Persona vectors' ΔP is the published template for a log-ratio-style score.** It is effectively "trait projection of the training response minus trait projection of the model's own response to the same prompt". The equivalent log-prob construction would be log P(judged-trait response) − log P(own response), but that log-prob version was not found in a published paper.
- **CAA shows that teacher-forced A/B log-prob can move while open-ended judge rates barely move** (sycophancy).

### Gaps
- Persona vectors: no per-response (sample-level) correlation between response-averaged projection and judge score was found. Exact r values for ΔP vs post-fine-tuning expression (Fig. 8, App. F) appear only in figures.
- The CAA metric is described only as "average token probabilities". It is unclear whether this is normalised over A and B.

## Q3. Log-prob of judged completions, log-ratios, first tokens or "turning points", annotated spans, and proxy-vs-judge gaps

### Takeaway
- **Sequence-level log-prob of judged completions:** used as an attribution objective (OpenAI Δ-attribution on C vs C′; CAFT attribution on CE loss over the fine-tuned model's own chat responses; Dunefsky promotion steering).
- **Per-token log-ratio between checkpoints with quantile-selected "pivot" tokens:** Que et al. 2026.
- **First-few-token concentration:** reported both for safety alignment (per-token KL vs base, Qi et al.) and for narrow fine-tune diffs (first 5 positions, Minder et al.).
- **LLM-annotated spans for misalignment:** no published use found.
- **Proxy-vs-judge gaps:** documented in several papers, in both directions.

### Cited Findings
- **Qi et al., "Safety Alignment Should Be Made More Than Just a Few Tokens Deep" (arXiv 2406.05946, ICLR 2025).** Per-token KL between aligned and base models on harmful-prompt responses is concentrated in the first few output tokens. The paper proposes a fine-tuning objective that constrains changes on those initial tokens. Follow-ups report the same first-token KL pattern in other settings. ShallowDefend (arXiv 2610.40627) reports divergence spread across the whole response in its setting. — [arXiv 2406.05946](https://arxiv.org/html/2406.05946v1); [search summary of follow-ups](https://arxiv.org/pdf/2610.40627)
- **Proxy moves, judge does not (OpenAI persona features).**
  - At about 5% malicious data, latent #10 rises while the misalignment eval scores 0% (Fig. 15).
  - Reward-hacking fine-tunes score 0% on misalignment, yet latent #10 activates above baseline (App. A).
  - The authors: "our understanding of the relationship between these latents and behavior is limited".
  - — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)
- **Proxy moves, judge does not (Que et al. 2026).** Generative behaviour is "an incomplete proxy for safety degradation". Llama-3.1-8B-IT and GPT-OSS-20B show ≤0.3% free-generation EM, yet teacher-forced pivot-token signals on "frozen response pairs" remain. Under ablation and amplification, the geometric-mean pivot probability shifts by −36.6% and +23.1% (Gemma-3-12B) and by −40.7% and +21.6% (GPT-OSS-20B). — [arXiv 2609.34970](https://arxiv.org/html/2609.34970)
- **Teacher-forced metric moves, judge barely moves (CAA sycophancy).** Small A/B shifts and open-ended scores of at most 1.58/10. — [arXiv 2312.06681](https://arxiv.org/html/2312.06681)
- **Attribution is only a local estimate (OpenAI Dec 2025).** The first-order approximation is "only decent if the gradient is mostly constant" and "is rather poor" on a sigmoid plateau, so attribution rankings and steering outcomes can disagree. — [OpenAI blog](https://openai.com/safety-alignment/sae-latent-attribution/)
- **Weak scalar-to-label signal (Soligo/Turner).** Rank-1 adapter scalars predict the judge label at only 0.62–0.69 accuracy, and become interpretable only after KL-gradient token filtering. — [arXiv 2506.11618](https://arxiv.org/html/2506.11618)

### Inferences
- **Proxy-only signals are common.** Several groups find teacher-forced or latent signals that persist when the judge rate is about 0%, notably at low data fractions and in models that rarely generate the behaviour. For low-base-rate behaviours (around 2% generation rate), expect log P losses to move well before, or without, judge-rate changes. Report both.
- **A token filter needs a rule.** The published options are a KL-gradient significance threshold, quantiles of the log-likelihood shift between checkpoints (or between LoRA on and off), and first-k positions. For a LoRA, Que's "end checkpoint vs start checkpoint" shift maps directly onto "LoRA vs base" on the same text.

### Gaps
- No paper found uses LLM-annotated token spans inside free-form answers to localize misalignment or persona traits. The only span-annotated steering found was for hallucination in vision-language models (arXiv 2606.07647), which is out of scope.
- No paper found reports a correlation coefficient between a sequence-level log P (of judged completions) and judge-rated generation rate across interventions.

## Q4. On-policy vs off-policy text

### Takeaway
Several papers explicitly prefer or test on-policy text:
- OpenAI says attribution is "best computed on on-policy completions".
- Persona vectors' ΔP subtracts the model's own response.
- CAFT uses the fine-tuned model's own chat completions.

Kirch et al. (2025) directly show that off-policy probe training data can fail on on-policy text for "text-ambiguous" behaviours. Sycophancy and deception are text-ambiguous; lists, metaphors and refusal are text-evident.

### Cited Findings
- **Kirch et al., "The Impact of Off-Policy Training Data on Probe Generalisation" (arXiv 2511.17408, Nov 2025).**
  - Eight behaviours: lists, metaphors, science, refusal, deferral, sycophancy, sandbagging, deception.
  - Off-policy = "Responses y are generated by a different model M′ ≠ M".
  - On-policy incentivised: "We remove p after sampling y and only compute activations A on [x;y]".
  - The authors argue that off-policy data works for "text-evident" behaviours but can hurt on-policy performance for "text-ambiguous" ones. Explicit instruction may yield "surface-similar text without the underlying cognitive process".
  - Generalisation to on-policy incentivised data correlates with generalisation to on-policy natural data at r = 0.793 (r = 0.639 for on-policy prompted).
  - The GPT-5-Nano judge was near chance on the sycophancy test sets (AUROC 0.518 and 0.493), while linear probes exceeded 0.9. Sycophancy labels therefore used counterfactual answers under neutral and eliciting prompt postfixes.
  - Heuristic: same-domain off-policy data beats on-policy data from another domain.
  - — [arXiv 2511.17408v3](https://arxiv.org/html/2511.17408v3)
- **OpenAI Dec 2025:** "attribution is best computed on on-policy completions, that is, completions that have been actually sampled by the model". — [OpenAI blog](https://openai.com/safety-alignment/sae-latent-attribution/)
- **Persona vectors ΔP:** off-policy Claude-written training responses minus the base model's on-policy responses. Raw projection without the on-policy subtraction is "less predictive" of post-fine-tuning trait shift. — [arXiv 2507.21509](https://arxiv.org/html/2507.21509)
- **OpenAI persona features D.7:** diffing on fine-tuning dataset examples rather than eval prompts drops the toxic-persona latent to rank #58. — [arXiv 2506.19823](https://arxiv.org/html/2506.19823)
- **Probes and textual evidence (arXiv 2509.21344):** probes can rely on textual evidence in the prompt or chain of thought. Sandbagging AUROC drops from 0.94 to 0.57 when that evidence is removed. This was taken from a search snippet and not read in full. — [arXiv 2509.21344](https://arxiv.org/html/2509.21344v2)

### Inferences
- Teacher-forcing judged text written by another model (e.g. a writer model producing goblin or cheer text) is the off-policy case. For text-ambiguous traits, a mask that lowers log P of such text may not lower the LoRA's own generation rate.
- The published fixes are:
  - score the model's own judged samples;
  - subtract the model's own response to the same prompt (ΔP style, or C − C′ pairs);
  - use counterfactual prompt pairs.

### Gaps
- No head-to-head on-policy vs off-policy comparison for log-prob-based (rather than probe-based) localization was found.
- The Kirch per-behaviour AUROC drops appear only in figures and were not extracted.
