# Learning in a Structured Parameter Space
## Full-rank ladder projections for parameter-efficient language models

**Research white paper and independent replication proposal | Version 0.1 | 29 December 2026 | Not peer reviewed**

## Abstract

Large language models learn dense linear transformations whose parameter counts increase approximately quadratically with hidden width. Can a model learn useful, high-rank transformations directly in a smaller structured parameter space rather than first learning a dense matrix and compressing it afterward? We investigate a two-stage product of sums of Kronecker products, inspired by a finite factorization framework in the anonymous GLN Lean repository. The representation has separate bounds on ordinary matrix rank and Kronecker realignment rank, allowing full ordinary rank despite relatively few learned coefficients. We train causal byte-level Transformers from scratch on a fixed TinyStories corpus, comparing full-width dense, narrower parameter-matched dense, conventional low-rank, and alternative ladder configurations. In our largest completed matched-data run, a 1,018,240-parameter ladder model achieved 1.35883 bits per byte on a separate held-out sample, versus 1.48694 for a 9,738,400-parameter dense model and 1.42333 for a 1,027,328-parameter narrow model. All three received 4,403,200 training byte targets. The ladder thus used 9.56× fewer trainable parameters than the wide dense model while producing 8.62% lower prediction loss in this single-seed experiment. Two-seed short-run pilots supported the direction of the result. Integer certificates verified ordinary and realignment ranks of all 84 projection matrices in the two long-trained ladder checkpoints. A skewed factor geometry reduced ideal projection MACs by 23.8%; a fused CUDA microbenchmark improved single-row latency, but larger batches and materialized training remained slower. These results establish finite algebraic and early-training feasibility, not model-level equivalence at billion-parameter scale. We propose a reproducible experimental program spanning 20–100M structured parameters, open 1B reference checkpoints, matched token and compute budgets, and independent measurements of language, reasoning, memory, and hardware efficiency.

**Keywords:** Kronecker factorization; structured neural networks; parameter efficiency; rank; quantization; transformer; computation cost; reproducible scaling experiments.

# 1. Introduction and scope

The working hypothesis is that useful transformations need not require one independent learned coefficient for every input-output connection. A structured matrix may encode several interactions through reusable factors. Its ordinary rank can remain high even though another representation of the same matrix, obtained by rearranging coordinate pairs, has low rank. Training in this space may change the inductive bias and allocation of capacity. Fewer coefficients do not, by themselves, imply less computation, equal learned information, or better generalization.

The immediate motivation was the finite ladder definition in `constantterm/gln`, pinned commit `2e2c0bfdd88e`. Its bounded integer, two-party factorization and composition framework inspired a practical neural parameterization. The present study uses only this finite algebraic component. It does not implement the repository's full asymptotic or geometric machinery, establish a Langlands result, rely on the validity of its claimed theorems, or infer an algorithm for arbitrary mathematical or AI problems [1, 2].

The experimental question is deliberately narrower: at a fixed data budget, can a wide structured Transformer learn a better predictive model per trainable coefficient than full-width or budget-matched conventional controls? A second, distinct question is whether an implementation can turn structured storage and arithmetic into hardware efficiency.

# 2. Related work

Kronecker realignment and approximation are established numerical linear algebra techniques [3]. Kronecker fully connected layers and tensor-train neural compression predate this work [4, 5]. Language-model compression using Kronecker products and a sparse residual is directly relevant [6]. Monarch matrices use products of structured factors with efficient training kernels [7]. LoRA is a low-rank adaptation method applied to existing pretrained models [8]; our rank-matched baseline instead learns its low-rank projections from scratch. These precedents are important. This paper does not claim invention of the Kronecker product, structured weights, or low-rank training. The contribution to investigate is the particular finite two-stage factorization, its explicit ordinary/realignment rank certificates, and their combined empirical evaluation under parameter, quality, and execution constraints.

# 3. Mathematical construction

## 3.1 Two-stage ladder representation

Let the input, intermediate and output spaces have dimensions ab, pq and cd, respectively. Use row-major indexing and identify vectors with matrices of shapes a×b, p×q and c×d. Define learned factors A_i ∈ R^(p×a), B_i ∈ R^(q×b), C_j ∈ R^(c×p), D_j ∈ R^(d×q). The first stage U and second stage O are sums of separable operators, and the effective weight matrix W is their composition:

```math
U=\sum_{i=1}^{s} A_i\otimes B_i,\qquad O=\sum_{j=1}^{s'} C_j\otimes D_j,\qquad W=OU.
```

The mixed-product identity of Kronecker products gives an exact expansion:

```math
W=\sum_{i=1}^{s}\sum_{j=1}^{s'}(C_j A_i)\otimes(D_j B_i).
```

The two stages are linear; introducing a nonlinear activation between them is a different architecture and invalidates this representation of W. The implementation learns the factors rather than a standalone dense W. A materialized W used by a matrix multiplication is derived state, not an extra independently trained parameter.

## 3.2 Two notions of rank

Ordinary rank is bounded by the narrowest linear space. Realign W into a matrix R(W) by grouping the output and input indices of the first coordinate together, and those of the second coordinate together. Then a single Kronecker term becomes an outer product. The expansion above proves:

```math
\operatorname{rank}(W)\le\min(ab,pq,cd),\qquad \operatorname{rank}(\mathcal R(W))\le\min(ac,bd,ss').
```

An ordinary rank constraint is a limit on the number of independent directions in the linear map. A realignment rank constraint is instead a restriction on how those directions are coupled across the chosen tensor partition. Full ordinary rank does not imply arbitrary expressivity: a full-rank matrix in the ladder family remains subject to the realignment restriction and potentially other algebraic constraints.

## 3.3 Parameter and arithmetic counts

Excluding all other model parameters, the number of trainable scalar coefficients in a ladder is:

```math
P=s(ap+bq)+s'(pc+qd).
```

The corresponding conventional dense map has ab×cd coefficients. For a stage from a×b to c×d using k terms, the direct implementation X ↦ Σ A_i X B_i^T can contract the first or second coordinate first. Counting one scalar multiply-accumulate as one MAC and ignoring memory movement, summation overhead, normalization and other network operations, the ideal stage count is:

```math
M=k\min(cab+cbd,\;abd+acd).
```

A ladder sums the costs of the two stages with their respective dimensions. Factorized activation, materialization, quantization, memory layout, and kernel launch overhead must be accounted for separately. For a square balanced shape a=b=p=q=c=d=√n and equal term count k, a dense n×n map has n² coefficients while the ladder has 4kn coefficients, and the ideal projection MAC count is 4kn^(3/2). Fixed-k ratios therefore improve as width grows, but fixing k also fixes the realignment rank cap k². Increasing model capability may require increasing k or changing the factor partition; there is no established scaling law for the required k.

Within the explicit two-stage separable-contraction class, ordinary rank at least R and realignment rank at least K imply the following lower bounds:

```math
P\ge 4R\sqrt K,\qquad M_{\rm direct}\ge 4R^{3/2} K^{1/4}.
```

The coefficient bound follows from AM–GM, since each stage has input and output dimensions at least R, and s s'≥K. The direct MAC bound additionally uses the per-stage rank cap s min(a,p) min(b,q), and applies only to the stated contractions, not all possible algorithms or kernels. Neither bound implies a model-quality or global minimum-size theorem.

## 3.4 Relationship to the finite GLN definition

The pinned source defines bounded integer two-party separable factorizations, ladders T=OU through a p×q intermediate space, and a finite Net feasibility condition with positive p, q, s, s', budget pqss'≤b and weighted logarithmic price [1]:

```math
\tau(\log p+\log q)+\rho\log s+\rho'\log s'.
```

With equal nonnegative term prices ρ=ρ' and fixed external partition, the rank inequalities imply lower bound τ log R + ρ log K. If pq=R and ss'=K are certified and the other feasibility conditions are met, the realized price attains that rank-derived lower bound. This is not the same objective as coefficient count or latency. The balanced trained examples attain the relevant rank caps; the fast skew geometry is dimension-capped at realignment rank 64 or 80, below its nominal term-product cap 144, so does not attain the corresponding term-price lower bound. The floating-point training relaxation is not itself the original integer source definition.

## 3.5 Integer deployment and verification

We train floating factors, optionally with straight-through rounding to a shared power-of-two scale per factor tensor and signed int8 coefficients. The effective quantized matrix is the product of four dyadic scales times an integer matrix. In the verification pipeline, exact integer composition/action and realignment equalities are checked in controlled bounded arithmetic. A nonzero r×r minor modulo a prime proves rational rank at least r. If that matches a proven upper bound, the rational rank is exact. We also reload compact factor payloads and compare logits against the materialized representation. This establishes representation identity and rank for the tested quantized projections; it does not establish the accuracy of the original unquantized model, nor a fully integer network (embeddings, norms and activations remain floating point).

# 4. Experimental methodology

## 4.1 Data and measurement

TinyStories is a synthetic simplified-English corpus [9]. We used the official GPT-4-generated text split at dataset revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. Complete stories were extracted from bounded byte ranges; partial documents were discarded and exact duplicates were checked after whitespace/case normalization. The initial training set contained 10,314,978 UTF-8 bytes (12,691 stories). The extended set contained 82,515,402 bytes (102,239 stories); validation contained 2,062,488 bytes; the first independent heldout 2,061,215 bytes; the second heldout 2,060,712 bytes. No exact normalized document overlap was found. Near-duplicate or semantic overlap was not exhaustively excluded. Corpus sizes are not training exposures: actual sampled byte targets are reported separately. The second holdout was inspected during the prior CPU pilot, but never used in fitting or selecting the GPU checkpoints.

All completed language experiments use **raw byte tokens (256 symbols), causal context 64 bytes**, tied input/output embeddings, pre-normalization and SwiGLU feed-forward blocks. These models are not instruction-tuned chatbots. We report bits per byte (BPB), i.e. cross-entropy in nats divided by log 2, and next-byte argmax accuracy. Lower BPB is better. We use matched sampled data sequences per seed, separate validation for checkpoint selection, fixed independent test offsets, and the same training schedule within each comparison. The small models and restricted corpus make these learning-dynamics experiments, not tests of broad knowledge, long-context behavior or mature general intelligence.

## 4.2 Control architectures

- Full-width dense: identical context, layers, hidden width, and attention geometry without ladder constraints.
- Narrow dense: reduced hidden width with close total parameter count.
- Conventional low-rank: an unrestricted product of two skinny matrices, parameter-matched where feasible, trained from scratch.
- Balanced ladder, quantization-aware ladder, skewed ladder: same wide hidden state but trained separable factors. The skewed version changes tensor-coordinate shapes and their realignment ranks, aiming to reduce ideal arithmetic. Mixed-weight comparisons quantize projection weights/factors with dyadic scales while leaving embeddings/norms FP32; floating comparisons are also recorded in the artifacts.

The full-width ladder and dense networks have similar activation dimensions but different stored coefficients. Narrow controls have smaller activation dimensions and may deploy in less memory even at a similar scalar count. Matched data exposure is not matched compute, hardware time or optimization opportunity.

# 5. Results

## 5.1 Scaling from approximately 100K to 10M dense reference parameters

| Wide dense reference | Balanced ladder | Parameter ratio |
|---:|---:|---:|
| 103,040 | 36,992 | 2.79× |
| 1,078,080 | 139,776 | 7.71× |
| 9,738,400 | 1,018,240 | 9.56× |

Different factor counts, widths, depths and overheads apply; these are observed architectural counts, not comparable mature-learning scaling laws. The first model had width 64, two blocks and k=4 terms per stage. At 1M reference scale we used width 160, four blocks and k=4. At 10M reference scale we used width 400, six blocks, eight heads, FFN 800 and k=12. A conventional dense block has four square attention projections and three FFN projections because of SwiGLU. Bias-free projection counts at width d and hidden FFN 2d are 10d² per block, excluding norms and embeddings.

## 5.2 Initial 100K-reference experiment: a negative result against the narrow control

Three seeds (42–44), each 2,048 updates ×16×64 = 2,097,152 byte targets; the separate test contained 98,304 fixed predictions/model. Mixed int8 evaluation, lower is better:

| Architecture | Params | BPB |
|---|---:|---:|
| Full dense | 103,040 | 1.92486 |
| Narrow dense | 37,800 | 2.26210 |
| Low-rank | 37,376 | 2.60202 |
| Ladder (float-trained; quantized for eval) | 36,992 | 2.34141 |

The ladder beat low-rank but did not beat narrow dense, and had approximately 21.6% higher loss than the same-width dense comparator. Its projection coefficient count dropped from 81,920 to 15,872 (5.16×); whole-network storage fell less (166,456 vs 100,576 mixed int8 bytes), and actual direct execution was slower. This failure is important: full ordinary rank alone does not preserve language-model quality.

## 5.3 Approximately 1M reference: a stronger result

The width-160 four-block dense reference contained 1,078,080 parameters. Two-seed 500-update pilots used 256,000 byte targets per arm and a 98,304-prediction fixed holdout. Mean mixed int8 BPB: dense 3.05661, balanced QAT ladder 3.08152 (139,776 params), narrow dense 3.24444 (144,368), low-rank 3.34805 (140,480). The balanced QAT ratio was 7.71× fewer parameters and 0.815% greater loss than wide dense at this short budget.

Longer 2,048-update runs used 1,048,576 byte predictions per model at seed 42. The original holdout BPB was 2.02019 for wide dense, 2.05167 for the 139,776-parameter ladder and 2.07703 for narrow dense. This is 1.56% higher loss for the ladder versus wide dense, with a smaller loss than narrow. A later matched experiment increased the ladder to k=8 (225,472 parameters) and compared it with a new 231,696-parameter dense control. On the second separate holdout (98,304 predictions each):

| Architecture | Params | BPB | Accuracy |
|---|---:|---:|---:|
| Wide dense | 1,078,080 | 2.01974 | 56.82% |
| k=4 ladder | 139,776 | 2.04452 | 56.69% |
| Narrow dense | 144,368 | 2.07167 | 56.48% |
| k=8 ladder | 225,472 | 1.94608 | 58.79% |
| Width-72 dense | 231,696 | 1.96981 | 58.65% |

The k=8 ladder used 4.78× fewer parameters and gave 3.65% lower loss than the wide dense reference, 1.20% lower than its closer parameter control. This is a single-seed result with an undertrained wide dense baseline. All 28 k=8 quantized effective projections had exact ordinary rank 160 and realignment rank 64.

## 5.4 Approximately 10M reference: two-seed preliminary replication

Width 400, six blocks, eight heads, FFN 800. Dense trainable count 9,738,400; ladder intermediate dimension 400 with k=12, count 1,018,240; narrow width 128 with 1,027,328; low-rank 1,009,600. Balanced and fast skew variants use the same parameter count. Training data available: 82.5M bytes; actual exposures 384 updates ×4×64 = 98,304 per model in each seed. We used seeds 42 and 43, and the second separate holdout at 32,768 fixed predictions per model.

| Model | Mean BPB | Mean accuracy |
|---|---:|---:|
| Dense | 3.29803 | 32.269% |
| Balanced ladder QAT | 3.18590 | 34.245% |
| Fast skew ladder QAT | 3.27259 | 32.959% |
| Narrow dense | 3.32733 | 32.570% |
| Low-rank | 3.41804 | 30.853% |

Balanced ladder improved mean loss by 3.40% versus wide dense and 4.25% versus narrow; both seeds individually had lower loss than wide dense. Fast skew won on average but not on both seeds. These are very early training runs: they consumed only ~0.01 byte targets per full dense parameter. All 168 trained ladder projection certificates from the two balanced and two fast checkpoints passed. No general reasoning or mature-learning assertion follows from these pilots.

## 5.5 Largest completed GPU run

NVIDIA L4; BF16 autocast for training, with AdamW, gradient clipping and matched cosine schedule; each of four models received 2,150 updates ×32×64 = 4,403,200 sampled byte targets from the extended corpus. This was one seed (42), not a multi-seed confirmation at the longer budget. Each selected model was evaluated on 98,304 fixed predictions in the original holdout and independently reloaded on CPU on another 98,304 predictions from the second holdout.

| Architecture | Params | Original BPB | Separate BPB |
|---|---:|---:|---:|
| Dense | 9,738,400 | 1.48836 | 1.48694 |
| Balanced ladder QAT | 1,018,240 | 1.35883 | 1.35883 |
| Fast skew QAT | 1,018,240 | 1.36853 | 1.36807 |
| Narrow dense | 1,027,328 | 1.42327 | 1.42333 |

| Architecture | Separate byte accuracy | Mixed int8 raw weight payload |
|---|---:|---:|
| Dense | 67.62% | 10,153,768 B |
| Balanced ladder | 70.49% | 1,434,112 B |
| Fast skew ladder | 70.27% | 1,434,112 B |
| Narrow dense | 69.32% | 1,160,360 B |

The balanced ladder reduced scalar parameters by 89.54% (9.56×) and mixed weight payload by 85.88% (7.08×) relative to wide dense, with 8.62% lower separate-holdout BPB and 4.53% lower than budget-matched narrow. The narrower dense model still has smaller mixed payload because its embeddings are narrower. The fast ladder has 7.99% lower loss than wide dense and 3.88% lower than narrow. Both longer-trained ladder checkpoints passed 84/84 exact integer projection certificates: ordinary rank 400 throughout; balanced realignment rank 144; fast realignment rank 64 in its 24 square projections and 80 in its 18 rectangular projections. Compact int8 factors independently reload with identical materialized logits. The maximum direct-versus-materialized FP32 logit differences were 3.15×10^-5 (balanced) and 1.40×10^-5 (fast).

Interpretation: **under this matched data schedule, a wide ladder with roughly one tenth as many trainable scalars performed better at the tested next-byte task.** The original wide dense model is substantially undertrained (approximately 0.45 byte targets per parameter). The test does not demonstrate equivalence to a fully pretrained language model, nor establish that parameter compression itself causes the improvement. Different inductive biases and capacity allocation may change early learning; the advantage could diminish or reverse with more and more diverse data.

# 6. Computation and execution trade-offs

## 6.1 Arithmetic is not training time

At width 400/depth 6, ideal direct projection cost per token (MACs) is 9.6M for wide dense, 18.288M for balanced k=12 ladder, and 7.3152M for fast skew ladder. The fast variant uses 23.8% fewer projection MACs than wide dense in this accounting; balanced is 90.5% higher. These counts omit attention, output logits, data movement and training backward operations. They also do not include the cost of materializing dense projections during training.

| Model | Actual L4 step training seconds | Targets/sec (approx.) |
|---|---:|---:|
| Wide dense | 46.46 | 94,765 |
| Balanced ladder | 240.70 | 18,293 |
| Fast skew ladder | 237.35 | 18,549 |
| Narrow dense | 37.80 | 116,474 |

The same-data longer run took about 5.2× as much actual training-step time for the balanced ladder as wide dense. Therefore the result does not establish lower training cost. The narrow dense model was faster still. A fair compute-efficiency claim must compare learning curves at equal measured time, hardware FLOPs, or energy, in addition to equal tokens.

## 6.2 CPU packed execution and actual GTX 1060 microbenchmarks

The CPU packed two-GEMM-per-stage implementation of the same trained fast-ladder projection weights approached its cached dense expansion's whole-model latency on a single-row input (2.343 ms vs 2.438 ms; not a robust speed win), while storing 4.073 MB vs 38.954 MB of FP32 weights. At prefill length64 it was slower (17.330 vs 15.790 ms); the benchmark excluded KV-cached historical decoding. The balanced variant was slower, particularly on prefill.

On a real GTX 1060, the original packed CuPy direct-projection microbenchmark was slower than cached dense across the tested dimensions and batches, despite reduced ideal MACs in some shapes. A subsequent custom fused CUDA kernel reduced launch overhead for synthetic FP32 fast-k12 and skew-k8 square/rectangular projections. Across two benchmark repetitions and 216 parity comparisons, synchronized host single-row latency improved 2.02–4.63× relative to cached dense, CUDA event timing improved 3.93–7.05×, and maximum relative L2 difference was 6.26×10^-7. At 64 rows the results were mixed and at 512 rows fused execution was slower. These are individual-projection measurements, not end-to-end GPU Transformer throughput, and Windows driver/submission effects may inflate isolated microbenchmark ratios. A production implementation needs trained-weight, warmed-up, full-network throughput and energy measurement over realistic token/batch distributions.

# 7. Negative controls and limits

- Direct post-hoc factorization of sampled real Qwen2.5-0.5B and SmolLM2-135M projections did not yield generic lossless reduction. In tested factorizations/reorderings the real weights had full ordinary rank and commonly high realignment rank; approximate errors at 2× coefficient reduction were substantial. We therefore train in the structured family instead of asserting arbitrary dense weights can be compressed. This preliminary investigation sampled 42 complete matrices, not every layer or model.
- The 100K-reference ladder lost to the narrower dense model at 2M byte targets. Layer-selective and low-rank residual hybrids had mixed or negative results, rather than universally improving quality.
- A synthetic withheld-operation-pair task demonstrated a specific reasoning limitation: three-seed direct unseen composition accuracy was 13.48% wide dense, 6.74% narrow, 7.97% low-rank, 8.33% ladder (chance 5.88%). Explicit sequential reuse of a predicted intermediate state raised dense, narrow and ladder to 100% in the first seed. Thus the architecture alone did not establish superior compositional generalization. Primitive learning and composition must be distinguished.
- Data is limited to short English synthetic stories, small context, sampled contiguous windows and short training schedules. Repeated comparisons against a holdout motivate new truly untouched test sets for future papers. Loss is a language prediction metric, not a measure of all intelligence. The longer result is single-seed; early two-seed results are insufficient statistical evidence for a general scaling law. All reported performance is machine- and implementation-specific.

# 8. Theoretical scaling frontier (hypotheses, not measurements)

Extrapolating only the recent architectural ratios, 7.7129× at 1.078M and 9.5640× at 9.738M, yields a two-point log-log slope of 0.09774. If that slope extended to a nominal 1B reference, the ratio would be approximately 15.04×, suggesting 66.5M structured parameters. Two points cannot establish a predictive law for achievable quality.

A separate constructive capacity calculation: take a dense reference with width 2,000 (40×50), SwiGLU FFN 4,000 (50×80), 25 blocks, tied byte vocabulary 256/context64. Wide dense projection coefficients total 1B, plus 844,000 other scalars. With the stated two-stage layout, the ladder total is:

```math
P(k)=1{,}577{,}500k+844{,}000.
```

| Terms per stage | Structured params | Approx. ratio vs 1.001B |
|---:|---:|---:|
| 12 | 19,774,000 | 50.6× |
| 24 | 38,704,000 | 25.9× |
| 60 | 95,494,000 | 10.5× |

k=12 preserves the term count but reduces the relative realignment cap. k=24 approximately preserves the previous balanced square realignment cap relative to the relevant 40² dimension (576/1600 vs 144/400). This comparison concerns structural rank capacity, not information content or intelligence. No experiment has shown these 20M, 39M or 95M architectures match a 1B language model. Subword vocabulary and longer contexts change both memory and coefficient accounting, often considerably.

# 9. Proposed experiments for independent researchers

## 9.1 Replicate learning advantage at meaningful data and compute budgets

Pre-register at least five independent training seeds and fixed heldout data. At the existing width-400 scale, evaluate 4.403M, 20M and 100M byte-target exposures and continue to saturation or a predetermined maximum. Keep batch stream, context, optimizer, checkpoint-selection and data splits identical for paired comparisons. Include full dense, parameter-matched dense, matched ordinary low-rank, a single Kronecker-sum stage, the balanced and fast two-stage ladders, alternative k values, and random/learned permutations of tensor-coordinate layouts. Compare floating and matched int8/QAT policies. Tune hyperparameters on separate validation under equal search budgets. The effect of changing width, depth, embedding capacity, initialization and training schedule must be separated from the representation itself.

Report both iso-token and iso-compute curves (loss against measured training FLOPs, GPU hours, and joules). Independent training seeds are the primary experimental units, not millions of correlated byte predictions. For heldout uncertainty, bootstrap whole documents and report a paired confidence interval; report variation across training seeds separately. A proposed success criterion is BPB within 1% relative of the full dense reference (noninferiority margin pre-registered) while strictly outperforming the matched narrow control on a truly untouched holdout. Falsify the quality-superiority hypothesis if effects disappear across seeds, reverse after sufficient training, or fail heldout domain replication. Falsify a compute-efficiency hypothesis if any advantage disappears at equal compute/time/energy.

## 9.2 An open, approximately 1B reference comparison

Pythia provides open 70M and 1B models (including deduplicated variants) with 154 released checkpoints, shared tokenizer and training sequence, and official data reconstruction tools [10]. Each model saw 299,892,736,000 tokens. The global training batch contained 2,097,152 tokens. Compare checkpoints at steps 1, 2, 4, 8, 16, 32 and 64 (2.097M, 4.194M, 8.389M, 16.777M, 33.554M, 67.109M and 134.218M targets), extending to later checkpoints only within budget. Use `utils/batch_viewer.py` and official pre-tokenized training data/indices where feasible. Use identical tokenizer, sequence boundaries, causal loss mask, context length and batch data order; preserve optimizer and LR schedule or state the differences explicitly. A partial or different corpus is merely an exposure-matched cross-corpus comparison, not an exact training reproduction. Evaluate the existing published checkpoints on the exact same new benchmark pipeline rather than comparing scores produced by different harness versions.

A full 300B-token training budget is a major compute undertaking, not a prerequisite for a useful early-stage comparison. For perspective, the conventional dense 6ND planning proxy for N=70M, D=300B tokens is 1.26×10^20 FLOPs; even an optimistic sustained 121 TFLOP/s would be roughly 12 days of uninterrupted GPU time, excluding data/optimizer/communication overhead [11, 12]. This is not a formal lower bound or reliable estimate for ladder computation, which may carry wider effective transformations and higher actual training cost. Measure real throughput at small scale first, compare at matched exposure milestones, and reserve final-volume experiments for groups with sufficient compute.

## 9.3 Proposed approximately 70M subword architecture and alternative budgets

Do not merely apply the byte-vocabulary formula to Pythia. Its 1B configuration uses hidden width 2,048, MLP width 8,192, 16 blocks, 8 heads, rotary positions and vocabulary 50,304 [10]. Untied dense lexical embedding and output matrices alone have over 206M coefficients at that width. For a 70M ladder experiment, a second compression decision is required. One illustrative design uses two separately factored lexical matrices, each a rank-r product of a 50,304×r and r×2,048 matrix, while using two-stage ladders for every attention and GELU FFN projection with intermediate width 2,048. This is a proposed new architecture, not an executed experiment. With square factors (32×64), MLP factors (64×128), bias-free projections and standard norm scalars, the estimated total is:

```math
P=1{,}146{,}880k+104{,}704r+135{,}168.
```

| Terms k | Lexical rank r | Estimated total params |
|---:|---:|---:|
| 12 | 64 | 20,598,784 |
| 24 | 128 | 41,062,400 |
| 37 | 256 | 69,373,952 |
| 52 | 384 | 99,979,264 |

Instantiate and independently audit every dimension and parameter count before training. Pythia uses projection biases; retaining them adds coefficients and changes estimates. Use bias-matched controls, matched lexical ranks, tied and untied embedding ablations, and embedding-only versus projection-only compression. Lexical rank is an additional information bottleneck, so it is important to disentangle it from the two-stage projections. Track ordinary rank, realignment caps, coefficient bit widths, activation memory and actual training FLOPs. The 20M/41M arms are deliberately aggressive falsification tests, not promised 1B equivalents. The 69.4M arm is a reasonable initial scale hypothesis; the 100M arm offers a capacity margin.

## 9.4 Test capabilities beyond prediction

Use heldout in-domain text and out-of-domain prose, code, factual knowledge and mathematics. Compare results with fixed task versions and prompts using a pinned language-model evaluation harness [13]. Include next-token perplexity and BPB (UTF-8 byte-normalization is necessary when tokenizers differ), LAMBADA-style cloze, ARC Easy/Challenge, PIQA, WinoGrande and SciQ where applicable; rerun all competing checkpoints under identical scoring and few-shot conditions. Record individual task accuracy, calibration, and document/item-bootstrap intervals rather than only an aggregate score. Respect dataset licenses and check contamination against training sources.

Use deterministic procedural generators with heldout seeds for direct compositional arithmetic, unseen operation combinations, multi-step algorithmic reasoning, retrieval with distractors, delayed recall, context-length scaling and novel entities. Include both direct answers and explicit intermediate computation when the question allows it; distinguish ability to learn primitives from ability to compose them. Analyze failures by difficulty and input length. A possible preregistered mature quality threshold is ≤1% relative BPB degradation and ≤3 percentage points aggregate task-accuracy degradation against the chosen 1B comparator, with confidence intervals and individual task outcomes. These margins are proposed, not established, and should be agreed before viewing final results. No finite benchmark proves equal intelligence.

## 9.5 Engineering and exactness challenges

Compare direct two-stage contraction, fused forward/backward kernels, blockwise and mixed-precision materialization, matched low-rank/structured baselines, and optimized dense kernels. Explore training with asymmetric shapes, term budgets by projection type, shared basis factors, increased factor count only in sensitive layers, learned permutations and hybrid residuals. Measure full-network prefill and KV-cached decode (not only one-token inputs), throughput and latency at multiple batch/context sizes, p50/p95 end-to-end latency, peak memory including weights, activations, optimizer and KV state, energy per processed token and per generated token. Use warmed-up repeated runs, synchronize GPU appropriately and record hardware, precision, power conditions, compiler and versions. A speedup for an isolated projection must not be marketed as a system speedup.

Publish numerical parity tolerances, exact integer certificates where feasible, shapes, scale tensors and serialized payload sizes. Check for hidden dense caches, float embeddings, scale overhead, alignment and activation storage. Test random dense matrices and unstructured datasets as negative controls. Run post-hoc factorization on real 1B weights only as a separate research question, with baseline quantization and quality tests; do not claim it from the train-from-scratch result.

# 10. Reproducibility and artifacts

The following companion archives were created for this study. They contain original experiment code, logs, stored metrics, trained checkpoints or compact models as indicated. They are retained by the project owner; sharing the manuscript alone does not distribute or grant access to these archives. Independent readers should request the corresponding archives or reimplement the equations using the pinned public data and protocol. No public code repository or peer-review status is asserted.

- `GLN-Ladder-Transformer-Trained-Experiment.zip` — initial 100K reference experiment, models and integer verification.
- `GLN-Scale-Experiments.zip` and `GLN-Scale-Checkpoints.zip` — initial 1M-scale training, selective/hybrid/shape tests and complete checkpoints.
- `GLN-10M-CPU-Experiments.zip` and `GLN-10M-CPU-Checkpoints.zip` — near-10M two-seed CPU pilot, width160 bridge tests, compact models and all selected checkpoints.
- `GLN-Ladder10M-Colab-Run.zip` — all four long GPU model checkpoints, data metadata, model/training code and run plan. SHA-256 `b1d5e3326f10fb8d3e4d5d2a290910a33c8019dbfc1757cc5c218d391973e4db`.
- `GLN-10M-GPU-Audit-and-Compact-Models.zip` — independent audit, compact balanced/fast factor files, equations, explicit scaling calculation, and runnable scripts. SHA-256 `f57333e29170c032a5e319fdbc164e827a2a6078cb93d3e0ce970abb6ccd5093`.
- `GLN-Fused-CUDA-Kernel-Benchmark.zip` — fused CUDA source, two hardware benchmark repetitions, parity and latency records.

The runnable architecture/trainer and corpus-preparation scripts are `model.py`, `train.py`, `fetch_corpus.sh`, `prepare_data.py`. `fetch_audit.sh`, `audit.py`, `summarize_gpu_audit.py` implement separate data verification and rank/equality audits. `generate_compact.py` loads the original compact model for byte prediction, not chat. `kernels.py` implements packed inference. The Colab notebook records L4 profiling, equal step count, device and actual data targets. The model audit retains per-projection modular certificate details and compact archive checksums. Source chunks hashes are recorded in metadata. Exact normalized deduplication and independent test ranges should be rechecked upon reproduction. The actual full training corpus is not redistributed in these archives; scripts fetch the pinned source.

Suggested research release: immutable git commit and tagged scripts, dataset/tokenizer revisions and exact hash manifests, training configs, seed logs, loss trajectories, runtime diagnostics, checkpoints at fixed target milestones, evaluation prompts and item-level results, certificate verifiers and known failures. Deposit enough information to reproduce negative results as well as positive ones. State all measured and unmeasured quantities and disclose AI-assisted experimentation; retain responsible human oversight of attribution and the final release.

# 11. Conclusion

The finite ladder representation provides an explicit way to exchange unrestricted dense coefficients for a structured, potentially full-rank family. In early matched-data language modeling, the best completed wide structured model used 1.018M rather than 9.738M parameters and achieved lower held-out loss on two separate samples after 4.403M targets per arm. Exact integer rank and factorization certificates verify what is represented. Negative findings at smaller scale, failure of direct pretrained-matrix factorization, and slower materialized training show why parameter count, capability and computational cost must be treated as separate questions. The evidence warrants larger and independently replicated experiments; it does not yet justify a promise that a 20–70M model can replace a fully trained 1B model.

# References

1. `constantterm/gln`. Finite Ladders/Defs.lean, pinned commit 2e2c0bfdd88e. [Source definition](https://github.com/constantterm/gln/blob/2e2c0bfdd88e/GaussianModel/Foundations/CostComplexityMeasures/Ladders/Defs.lean). The finite definitions are used as inspiration, not a reliance on the repository's claimed conjecture proofs.
2. Andrew V. Sutherland. [Independent verification of the GLN Lean submission](https://math.mit.edu/~drew/gln/). Formal checking and equivalence of named mathematical statements are separate questions.
3. Charles F. Van Loan and Nikos Pitsianis. [Approximation with Kronecker Products](https://ecommons.cornell.edu/entities/publication/ad6a5c71-2632-4652-b33a-72016d7abc4d). 1992 report / 1993 publication.
4. Shuchang Zhou and Jia-Nan Wu. [Compression of Fully-Connected Layer in Neural Network by Kronecker Product](https://arxiv.org/abs/1507.05775). 2015.
5. Alexander Novikov et al. [Tensorizing Neural Networks](https://arxiv.org/abs/1509.06569). 2015.
6. Urmish Thakker et al. [Compressing Language Models using Doped Kronecker Products](https://arxiv.org/abs/2001.08896). 2020.
7. Tri Dao et al. [Monarch: Expressive Structured Matrices for Efficient and Accurate Training](https://proceedings.mlr.press/v162/dao22a.html). ICML 2022.
8. Edward J. Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). 2021.
9. Ronen Eldan and Yuanzhi Li. [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759). 2023. [Pinned dataset](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).
10. Stella Biderman et al. [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://proceedings.mlr.press/v202/biderman23a.html). ICML 2023. [Training data, code, checkpoints](https://github.com/EleutherAI/pythia); [1B configuration](https://huggingface.co/EleutherAI/pythia-1b-deduped/raw/main/config.json).
11. Jordan Hoffmann et al. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). 2022.
12. NVIDIA. [L4 Tensor Core GPU specifications](https://www.nvidia.com/en-us/data-center/l4/). Peak sparse vs dense rates must be distinguished; realized throughput is workload-dependent.
13. EleutherAI. [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness). Pin version, task configs and evaluation prompts for future comparisons.
