# VEXT Curriculum Roadmap

The full lesson map: **Part → Module → Chapter → Subtopics.**

- One **chapter** = one JSON file = one pass through the 5 stages (Understand → Reinforce → Practice → Test → Apply). Aim for **45–90 minutes** of learner time per chapter.
- One **module** = one folder in `src/content/modules/<module-id>/`, with a `config.json` listing its chapters in order.
- **Parts** group modules. They come from `plan.txt` and are called Parts (not Phases) so they don't clash with the build phases in `docs/PHASE_1_PLATFORM_READINESS.md`.

The ids and slugs below are the ones to use in `config.json`. Change them here first if you rename anything.

---

## Where we are, and how to go on

*For everybody who continues here: a new chat with Claude, Antigravity, or a person. Keep this section up to date.*

**State on 2 January 2027**
- Parts **A, B and C are written** (122 chapters). B2.7 and C3.8 are the two models for a project chapter.
- Part **D has begun**: see the tracker at the end for the chapters that are written. Parts **E and F are planned** below, chapter by chapter.
- The owner has more plans for Part B. Don't start anything new there before she has shared them.

**What comes next, in this order**
1. **The setup patch**: done. What it changed is in "Setup before D1.1" below.
2. **The next chapter of Part D** that isn't in the tracker yet, in order. Then Part E, and then Part F.

**What the owner has decided**
- The order is: language (D), transformers (E), reinforcement learning (F), and then LLMs, LLM engineering and agents. Computer vision, and speech and audio, come later.
- [aiengineeringfromscratch.com](https://aiengineeringfromscratch.com/) is the yardstick for *coverage*: whatever it teaches, VEXT teaches at least as deeply. Its lessons are open: [github.com/rohitg00/ai-engineering-from-scratch](https://github.com/rohitg00/ai-engineering-from-scratch), folder `phases/`. Read the matching lesson before writing a chapter. Don't copy its text, its template or its kind of problems. VEXT has its own five stages and its own problems.
- Somebody who finishes the course should be able to do the job. Hard topics get the room they need.
- One chapter = one patch. The owner applies the patches herself. Nobody pushes or opens a pull request without asking her.

**Careful: the finished JSON files are newer than their generators**

The chapters have been improved directly in `src/content/modules/` (better hints, clearer worked examples, smoother English), and most of these changes are *not* in the Python scripts. So:
- **Never run an old generator again for a finished chapter of A, B or C1.** It would overwrite the improvements. For a small change, edit the JSON directly, and make the same change in the script if the sentence is there, too. Then run the checks.
- For a new chapter, the generator is the source, until somebody edits its JSON by hand.

**What the owner improved, so write like this from the start**
- **Hints in Practice don't give the solution away.** Name the formula or the method, and not the numbers. Not `$4 \cdot \ln 10$`, but *Multiply the term frequency by the IDF value from the previous question.*
- **The right answer in a quiz doesn't stand out.** It's about as long as the others, and its reason goes into the explanation. Wrong options are mistakes that people really make ([rules](CONTENT_GUIDE.md#good-options-the-right-answer-doesnt-stand-out)). Check with `python3 scripts/content/prose.py options D2.1`.
- **A worked example begins with its problem.** Put the question into the block's `content` field (it's shown above the steps), and give it a clear title. The reader has to know what's being calculated before the first step.
- **Smooth, natural English.** Simple words, but whole sentences that connect to each other. No chains of very short fragments. Good models: `01-tensors-and-einsum` and `07-graphs` in `math-for-ai`.

**Read these, in this order:** this file → [`LEARNING_EXPERIENCE.md`](LEARNING_EXPERIENCE.md) (datasets, projects, good problems) → [`CONTENT_GUIDE.md`](CONTENT_GUIDE.md) (the JSON format) → [`scripts/content/README.md`](../scripts/content/README.md) (the generators). Then look at one finished generator: `b2_7_project.py` for a project, `c3_4_loop.py` for a chapter in Colab, and `c2_7_layernorm.py` for one in the browser.

---

## Overview

| Part | Modules | Chapters | Status | Main sources |
|------|---------|----------|--------|--------------|
| **A. Math for ML** | A1–A7 | 52 | written | *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong), "MML" |
| **B. Classical ML** | B1–B7 | 44 | written | *ISLP* (theory), *Hands-On ML* (Géron, code), *PRML* (Bishop, deep maths) |
| **C. Deep Learning Foundations** | C1–C3 | 26 | written | *Deep Learning* (Goodfellow et al.), *Deep Learning with PyTorch* / fast.ai |
| **D. Language** | D1–D5 | 40 | planned | *Speech and Language Processing* (Jurafsky, Martin, 3rd edition draft, free online), "SLP3" · key papers |
| **E. Transformers** | E1–E3 | 22 | planned | The original papers · SLP3 |
| **F. Reinforcement Learning** | F1–F4 | 20 (3 optional) | planned | *Reinforcement Learning: An Introduction* (Sutton, Barto, 2nd edition, free online), "SB" · key papers |
| **Total** | **29 modules** | **204 chapters** | | |

After that, not split yet: LLMs from scratch, LLM engineering, agents, computer vision, speech and audio, and electives. See "After Part F".

### How the parts depend on each other

```
A1 Linear Algebra ──► A2 Analytic Geometry ──► A3 Matrix Decompositions ─┐
                                                                          ├──► B5 Unsupervised (PCA)
A4 Vector Calculus ──► A6 Optimization ──► B2 Linear Models ──► C1 Neural Nets ──► C2 Training ──► C3 PyTorch
A5 Probability ──────► B1 ML Foundations (MLE/MAP) ──► B3, B4, B5                                     │
                                                                                                      ▼
B7.1 Text, B3.2 Naive Bayes, A7.8 Markov chains ──► D1 Words ──► D2 Sequences ──► D3 Structure ──► D4 Understanding ──► D5 Conversation
                                                                  │
                                                                  ▼
                               D2.8 Attention ──► E1 The Transformer ──► E2 Model Families ──► E3 Fast and Large
                                                                                   │
A7.8 Markov chains, C3 PyTorch ──► F1 Trial and Error ──► F2 Policy Gradients ──► F3 RL for Language Models ──► LLMs, agents
```

- A5 uses integrals from A4.3 (densities, expected values), so finish at least A4.1–A4.3 before A5.4.
- **D4 and D5 use ready-made transformers as a tool.** Chapter D4.1 explains what goes in and what comes out. How they work inside comes in Part E. Nothing in D4 or D5 may depend on details that haven't been taught yet.
- F1 and F2 need no language. F3 needs E2.3 (GPT).

Inside a module, chapters unlock in order (build task T10). Across modules, the arrows show what a learner should finish first. The app doesn't enforce this between modules yet.

### Legend for the tables

- **Lens:** a visualizer from `VisualizerRegistry`: `geometry`, `grid`, `graph`, `pipeline`, `comparator`, `boundary`, `loss`, `distribution`, `probability`, `simulator`, `playground`, `sandbox`, `interpreter`. **NEW:** marks a visualizer that has to be built before that chapter.
- **Apply:** the small project for the Apply stage, graded with Python `tests` in Pyodide, or solved in Colab and checked by its output.
- **Runs** (from Part D on): *browser* = NumPy and plain Python on the page. *Colab* = a notebook made with `notebook_kit.py`.
- **Site** (from Part D on): the matching lesson of aiengineeringfromscratch.com, as `phase·lesson`. **New** = the phase has no separate lesson for it.
- **Src:** where the facts come from. Always write in our own words.

---

## Part A: Math for ML

*Goal: understand the spaces data lives in and how things move through them, before writing ML code.*

### A1. Linear Algebra (`linear-algebra`)

**Src:** MML Ch. 2. **Note:** the 6 chapters that already exist are kept; two new ones are inserted at 05 and 06, so the slugs are renumbered.

| # | Chapter (id / slug) | Subtopics | Lens | Apply |
|---|---------------------|-----------|------|-------|
| 1 | `la-systems` / `01-systems-of-equations` | What a linear equation is · systems as intersecting lines/planes · no / one / infinitely many solutions · matrix form $Ax=b$ | geometry | Classify a 2×2 system by its solution count |
| 2 | `la-matrices` / `02-matrices` | Matrix addition & scaling · matrix multiplication (row·column, and as composition) · identity, inverse, transpose · properties (not commutative) | grid | Implement `matmul` with loops; check it against `@` |
| 3 | `la-gaussian` / `03-gaussian-elimination` | Elementary row operations · row-echelon & reduced form · pivots, free variables · solving $Ax=b$ · computing an inverse | grid, NEW: `row-reduction` stepper | Write `rref(A)` |
| 4 | `la-vector-spaces` / `04-vector-spaces` | Groups (brief) · vector space axioms · subspaces · span | geometry | Test whether a set of vectors is closed under addition/scaling |
| 5 | `la-independence` / `05-linear-independence` | Linear combinations · linear independence · testing with Gaussian elimination | geometry | `is_independent(vectors)` |
| 6 | `la-basis-rank` / `06-basis-and-rank` | Generating sets & basis · coordinates · dimension · rank · rank–nullity · column space & null space | geometry, row-reduction, matrix-transform | Compress a sensor log: `rank`, then the rank factorization $M = BC$ from `rref` |
| 7 | `la-linear-mappings` / `07-linear-mappings` | Linear maps · matrix of a map · kernel & image · basis change · injective/surjective/bijective | geometry (transform animation) | Apply a 2D transform to a shape; find its kernel |
| 8 | `la-affine-spaces` / `08-affine-spaces` | Affine subspaces (lines/planes not through 0) · affine maps · link to $y = Wx + b$ in ML | geometry | Solve any system completely: particular solution + null-space basis, then the feasible tea blends |

### A2. Analytic Geometry (`analytic-geometry`)

**Src:** MML Ch. 3.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `ag-norms` / `01-norms` | Norm axioms · $\ell_1$, $\ell_2$, $\ell_\infty$ · unit balls · why ML cares (regularization) | geometry, NEW: `unit-ball` | Implement 3 norms; plot the unit balls |
| 2 | `ag-inner-products` / `02-inner-products` | Dot product · general inner products · symmetric positive-definite matrices | geometry | Inner-product toolkit: `inner`, Gram matrix, `is_inner_product`, and a witness vector proving a matrix isn't one |
| 3 | `ag-lengths-angles` / `03-lengths-distances-angles` | Length & distance from inner products · angle between vectors · cosine similarity | geometry | Mini search engine: `cosine_similarity`, bag of words, rank Meena's menu by it (and watch raw distance get it wrong) |
| 4 | `ag-orthogonality` / `04-orthogonality` | Orthogonal vectors & matrices · orthonormal basis · Gram–Schmidt · orthogonal complement | geometry | `gram_schmidt(vectors)`, then `qr(A)` from it |
| 5 | `ag-projections` / `05-orthogonal-projections` | Projection onto a line · projection onto a subspace · projection matrix · link to least squares | geometry | Projections, then a least-squares solver: normal equations (rejecting collinear columns), then QR with back substitution |
| 6 | `ag-rotations` / `06-rotations` | Rotation matrices in 2D/3D · properties · inner products of functions (brief, optional) | geometry | Straighten a tilted menu photo: rotate about a centre, check distances are kept, estimate the tilt angle and undo it |

### A3. Matrix Decompositions (`matrix-decompositions`)

**Src:** MML Ch. 4.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `md-determinant-trace` / `01-determinant-and-trace` | Determinant as area/volume scale · computing it · invertibility test · trace | geometry (area scaling) | `det` by cofactor expansion and by elimination; a pivot-based invertibility test; orientation and triangle areas |
| 2 | `md-eigen` / `02-eigenvalues-eigenvectors` | Eigenvectors as "directions that only stretch" · characteristic polynomial · eigenspaces · examples | geometry, NEW: `eigen-explorer` | Power iteration, then a Markov chain's stationary distribution, then a tiny PageRank |
| 3 | `md-lu-cholesky-qr` / `03-lu-cholesky-qr` | LU (elimination as a factorisation, pivoting) · Cholesky for positive-definite matrices · QR recap · which to use when, with costs | grid | LU and triangular solves; Cholesky, Gaussian sampling and log-det; one system solved three ways |
| 4 | `md-eigendecomposition` / `04-eigendecomposition-diagonalization` | Diagonalization $A = PDP^{-1}$ · symmetric matrices & spectral theorem · matrix powers | geometry | Diagonalise and forecast week 100; Fibonacci in closed form; matrix square root and whitening |
| 5 | `md-svd` / `05-singular-value-decomposition` | SVD geometry (rotate–stretch–rotate) · computing it · relation to eigendecomposition · condition number · pseudo-inverse | geometry | SVD from the spectral theorem; condition number and measured error amplification; pseudo-inverse for a rank-deficient regression (images move to A3.6) |
| 6 | `md-approximation` / `06-matrix-approximation` | Low-rank approximation · Eckart–Young · image compression · family tree of decompositions | grid, comparator | Compress a generated 32 × 32 sign image to rank *k* (chosen by energy); the error-vs-*k* curve from singular values; low-rank denoising |

### A4. Vector Calculus (`vector-calculus`)

**Src:** MML Ch. 5 for 04–08. MML assumes school calculus, so 01–03 build it first from any calculus text (e.g. the free *OpenStax Calculus, Vol. 1*).

**Why 8 chapters, not 6:** the original plan put "what a derivative is, every rule, and Taylor series" into one chapter and had no integrals at all, although A5 needs them for densities and expected values.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `vc-derivatives` / `01-functions-and-derivatives` | Functions & graphs · derivative as slope and rate of change · limits (intuition only) · derivatives of powers, $e^x$, $\ln x$ · the sigmoid and its derivative $\sigma(1 - \sigma)$ | NEW: `function-plot` (tangent line) | Forward/central differences; sigmoid and ReLU with their slopes; climb to Meena's revenue-maximising price |
| 2 | `vc-chain-taylor` / `02-chain-rule-and-taylor` | Sum, product, quotient rules · the chain rule · derivatives of compositions used in ML (softplus, $\log\sigma$, $e^{-x^2}$) · Taylor series & local approximation | `function-plot` (Taylor terms) | `compose_grad` and softplus / log σ / Gaussian-bump derivatives checked numerically; Taylor-approximate $e^x$ and $\sin x$; terms needed vs distance from the centre |
| 3 | `vc-integrals` / `03-integrals` | Integral as area and accumulation · fundamental theorem of calculus · integrals of common functions · numerical integration (Riemann sums, trapezoid) · preview: probability as area | `function-plot` (shaded area) | Riemann sums and the trapezoid rule (error ÷4 when $n$ doubles); normal probabilities as areas, checked against `math.erf`; AUC of an ROC curve |
| 4 | `vc-partials-gradients` / `04-partial-derivatives-gradients` | Partial derivatives · the gradient vector · directional derivative; gradient = steepest ascent, ⟂ contours · critical points & saddles · gradient of a regression loss | `loss` (contour), NEW: `gradient-field` | Numerical gradient in any dimension; directional derivatives and steepest direction; analytic MSE gradient and gradient descent for a line |
| 5 | `vc-jacobians` / `05-gradients-of-vector-functions` | Vector-valued functions · Jacobian (rows = output gradients) · local linear approximation · determinant of the Jacobian: area scaling, polar coordinates, change of variables · diagonal activation Jacobians · densities under a map | geometry, `matrix-transform` | Numerical Jacobian; `|det J|` checked against real area stretching (squaring map, polar); sigmoid-layer Jacobian; density of $y = ax + b$ |
| 6 | `vc-matrix-gradients` / `06-gradients-of-matrices` | Gradients w.r.t. matrices · shapes & layout conventions · identities ($a^\top x$, $x^\top Ax$, $\|Ax - b\|^2$ → normal equations, $a^\top Xb$) · dense-layer gradients $\delta x^\top$, $W^\top\delta$ · softmax + cross-entropy gives $p - y$ | grid | Any-shape numerical gradient; least-squares gradient and normal equations; quadratic-form and bilinear identities; softmax-CE and dense-layer backward, all checked with finite differences |
| 7 | `vc-backprop` / `07-backpropagation-autodiff` | Computation graphs · forward & backward pass, fan-out sums · forward vs reverse mode (JVPs vs VJPs) · memory of stored activations · depth multiplies gradients (vanishing/exploding) · gradient checking | `computation-graph` | Tiny autodiff `Value` class for `+`, `*`, `sin`, `sigmoid`; `grad_check`; train a neuron with it |
| 8 | `vc-hessian` / `08-hessian-multivariate-taylor` | Second derivatives & Hessian (symmetric) · curvature & eigenvalues · second-order multivariate Taylor · minima/maxima/saddles (second-derivative test) · Newton's method · learning-rate limit $2/\lambda_{\max}$ & conditioning | `gradient-field`, `function-plot` | Numerical Hessian; classify critical points by eigenvalues; `taylor2`; Newton (quadratic in 1 step, Rosenbrock in 6); `max_stable_lr` |

### A5. Probability & Statistics (`probability`)

**Src:** MML Ch. 6 for 01–07 · *Think Stats* (Downey) or *All of Statistics* (Wasserman) for 08–10 · *Deep Learning* (Goodfellow et al.) §3.13 for 11. MLE/MAP stay in B1.4 (MML Ch. 8.3).

**Why 11 chapters, not 6:** MML Ch. 6 is a probability refresher with almost no statistics. The original plan had no expectation chapter, no law of large numbers, no estimation or hypothesis testing, and no entropy / cross-entropy / KL, although cross-entropy *is* the classification loss. Conjugacy became an optional section of 09; the exponential family is dropped (it can come back in B1 if a chapter needs it).

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `pr-foundations` / `01-probability-foundations` | Sample space, events, probability axioms · interpretations (frequentist vs Bayesian) · counting (brief) · random variables | probability | Simulate dice; compare frequencies to theory |
| 2 | `pr-rules-bayes` / `02-sum-product-bayes` | Joint, marginal & conditional probability · product rule · sum rule · Bayes' theorem · independence · base-rate fallacy (medical test) · odds form & repeated evidence | `bayes-box`, `function-plot` | Bayesian spam score for a word (with smoothing), then for several words |
| 3 | `pr-discrete` / `03-discrete-distributions` | PMF & CDF · Bernoulli, binomial, categorical/multinomial, geometric, Poisson · joint & marginal tables | `distribution-lab` | Model a stall's counts: binomial vs Poisson by log-likelihood; plan stock with the CDF |
| 4 | `pr-continuous` / `04-continuous-distributions` | Densities: probability as area (A4.3) · CDF & quantiles · uniform, exponential · change of variables · inverse-CDF sampling | `function-plot`, `distribution-lab` | Inverse-CDF sampling of the exponential; check with a density histogram and the largest CDF gap |
| 5 | `pr-expectation` / `05-expectation-and-variance` | Expected value · linearity of expectation · variance & standard deviation · rules for sums and scaling · sample mean & sample variance ($n - 1$) · conditional expectation | `function-plot`, `distribution-lab` | Expected values by simulation vs by formula; one-pass mean & variance |
| 6 | `pr-covariance` / `06-covariance-correlation-independence` | Covariance & correlation · covariance matrix · independence vs zero correlation · variance of a sum · confounders: correlation is not causation | `distribution-lab` (2D), `scatter-fit` | Covariance & correlation matrix from scratch; redundant features |
| 7 | `pr-gaussian` / `07-gaussian-distribution` | 1D & multivariate Gaussian · marginals & conditionals · linear transforms & sums of Gaussians · why it's everywhere | `function-plot`, `distribution-lab` (2D) | Fit a Gaussian to data; sample from it with Cholesky (A3.3) |
| 8 | `pr-limit-theorems` / `08-law-of-large-numbers-and-clt` | Law of large numbers · central limit theorem · standard error $\sigma/\sqrt{n}$ · when the CLT fails (heavy tails) | `function-plot`, `distribution-lab` | Watch averages of a skewed distribution turn Gaussian; measure the standard error |
| 9 | `pr-estimation` / `09-estimation-and-confidence-intervals` | Estimators · bias, variance and MSE of an estimator · confidence intervals · the bootstrap · optional: Bayesian credible intervals with Beta–Bernoulli conjugacy | `function-plot` | Bootstrap a confidence interval for average chai sales |
| 10 | `pr-hypothesis-testing` / `10-hypothesis-testing-and-ab-tests` | Null & alternative hypotheses · test statistics, p-values (and how they're misread) · permutation tests · A/B testing · multiple comparisons | `function-plot` | A/B test two chai recipes with a permutation test |
| 11 | `pr-information-theory` / `11-entropy-cross-entropy-kl` | Information & surprise · entropy · cross-entropy · KL divergence · why cross-entropy is the classification loss (used in B2.6, C1.4) · perplexity · mutual information | `function-plot` | Entropy, cross-entropy and KL from scratch; check $H(p, q) = H(p) + D_{KL}(p \| q)$ |

### A6. Continuous Optimization (`optimization`)

**Src:** MML Ch. 7.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `op-gradient-descent` / `01-gradient-descent` | Descent idea · update rule · stopping · convergence on a bowl · condition number & feature scaling · saddle points | `function-plot`, `optimizer-race` | Gradient descent on a 2D quadratic; forecast the number of steps from the eigenvalues |
| 2 | `op-step-size-momentum` / `02-step-size-and-momentum` | Learning rate too small/large · divergence · choosing a rate · momentum & effective rate | `function-plot`, `optimizer-race` | Compare learning rates; add momentum |
| 3 | `op-sgd` / `03-stochastic-gradient-descent` | Mini-batches · noisy gradients · batch size trade-offs · noise floor & falling rate | `function-plot`, `optimizer-race` | SGD vs full-batch on linear regression |
| 4 | `op-constrained` / `04-constrained-optimization-lagrange` | Constraints · Lagrange multipliers · geometric picture · shadow price · KKT (inequalities) · projection | `constraint-plot`, `function-plot` | Maximize area with a fixed perimeter |
| 5 | `op-convex` / `05-convex-optimization` | Convex sets & functions · why convex means "one minimum" · Newton's method with the Hessian (A4.8, brief) · linear/quadratic programs (brief) | `function-plot` | Check convexity numerically on a grid |

### A7. Math for AI (`math-for-ai`)

**Src:** Higham, *Accuracy and Stability of Numerical Algorithms* · Bishop, *PRML* Ch. 11 · Wasserman, *All of Statistics* · Strang, *Linear Algebra and Learning from Data* · Newman, *Networks*. The mathematics behind today's AI systems that A1–A6 don't cover.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `ma-tensors` / `01-tensors-and-einsum` | Axes and shapes · strides, reshape and transpose · broadcasting and its silent bugs · einsum · cost and order of a contraction | `grid`, `tensor-shape`, `function-plot` | Broadcasting and einsum from scratch |
| 2 | `ma-numerics` / `02-numerical-stability` | Floating-point numbers · rounding and cancellation · overflow, log-sum-exp · conditioning · half precision and loss scaling | `function-plot`, `grid` | Stable softmax, variance and solver checks |
| 3 | `ma-sampling` / `03-sampling-methods` | Monte Carlo · inverse CDF and rejection · importance sampling · Markov chains, Metropolis and Gibbs · temperature, top-k, top-p | `function-plot`, `distribution` | A sampler for a language model, and Metropolis |
| 4 | `ma-stats-tests` / `04-statistical-tests` | t-tests, paired and unpaired · chi-squared · ANOVA · rank tests · power and sample size · multiple comparisons | `function-plot`, `distribution` | A test toolbox that compares two models |
| 5 | `ma-complex` / `05-complex-numbers` | Arithmetic with i · polar form and Euler's formula · multiplication as rotation · roots of unity · rotary position embeddings | `geometry`, `function-plot` | Rotations and RoPE with complex numbers |
| 6 | `ma-fourier` / `06-fourier-transform` | Signals as sums of waves · DFT and FFT · spectrum, aliasing and leakage · convolution theorem · positional encodings | `function-plot`, `distribution` | An FFT from scratch that finds rhythms |
| 7 | `ma-graphs` / `07-graphs` | Nodes, edges, adjacency matrix · walks and paths · PageRank · Laplacian and spectral clustering · message passing | `graph`, `grid` | PageRank and a first graph neural network layer |
| 8 | `ma-random-processes` / `08-random-processes` | Random walks and Brownian motion · Markov chains and stationary distributions · mixing time · the forward process of diffusion models | `function-plot`, `distribution` | A Markov text generator and a noise schedule |

---

## Part B: Classical Machine Learning

*Goal: draw boundaries and fit lines before building brains.*
Code in this part uses **NumPy and scikit-learn**. Both run in Pyodide.

### B1. ML Foundations (`ml-foundations`)

**Src:** ISLP Ch. 2, 5 · Géron Ch. 1–2 · MML Ch. 8.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `mf-what-is-ml` / `01-what-is-machine-learning` | Supervised vs unsupervised vs RL · regression vs classification · the model–loss–optimizer recipe · generalization & baselines | `pipeline`, `scatter-fit`, `boundary-painter`, `cluster-animator` | Frame 5 real problems as ML tasks; fit a line and a threshold; compare with a baseline |
| 2 | `mf-data-splits` / `02-train-validation-test` | Why we split · train/val/test · data leakage · i.i.d. assumption · group & time splits · precision of a test score | `pipeline`, `loss`, `function-plot` | Find the leak in a broken pipeline |
| 3 | `mf-bias-variance` / `03-bias-variance-tradeoff` | Under/overfitting · bias–variance decomposition · model complexity curve · learning curves & diagnosis | `fit-lab`, `function-plot`, `boundary-painter`, `loss` | Fit polynomials of degree 1–15; plot train vs val error |
| 4 | `mf-mle-map` / `04-mle-and-map` | Likelihood · maximum likelihood · MAP & priors · link to loss functions & regularization | `function-plot` | MLE of a Gaussian's mean and variance; MAP for a rate and for linear weights |
| 5 | `mf-regression-metrics` / `05-regression-metrics` | MSE, RMSE, MAE, $R^2$ · choosing a metric · outliers · mean vs median | `function-plot`, `scatter-fit` | Implement all 4 metrics |
| 6 | `mf-classification-metrics` / `06-classification-metrics` | Confusion matrix · accuracy, precision, recall, F1 · ROC & AUC · thresholds & costs · rare classes | `threshold-slider`, `function-plot` | Plot ROC from scores; compute AUC |
| 7 | `mf-cross-validation` / `07-cross-validation` | k-fold CV · stratified CV · leave-one-out · CV for model selection · one-standard-error rule | `fit-lab`, `function-plot`, `loss` | Write k-fold CV by hand |

### B2. Linear Models (`linear-models`)

**Src:** ISLP Ch. 3, 4, 6 · Géron Ch. 4 · MML Ch. 9.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `lm-linear-regression` / `01-linear-regression` | Model $y = w^\top x + b$ · least squares · normal equations · geometric view (projection) · interpreting weights & confounders · standard errors · one-hot | `scatter-fit`, `function-plot`, `geometry` | Normal-equation regression from scratch |
| 2 | `lm-gd-regression` / `02-regression-with-gradient-descent` | MSE gradient · batch vs SGD · feature scaling · online learning · early stopping | `optimizer-race`, `loss` | GD regression; match the closed form |
| 3 | `lm-polynomial` / `03-polynomial-features` | Basis functions · polynomial regression · overfitting again · interactions · hinges · cyclic features | `function-plot`, `fit-lab` | Polynomial features plus regression |
| 4 | `lm-regularization` / `04-ridge-lasso` | Ridge ($\ell_2$) · Lasso ($\ell_1$) and sparsity · Elastic Net · choosing $\lambda$ | `function-plot`, `unit-ball`, `fit-lab` | Ridge and lasso (coordinate descent) from scratch; lasso path |
| 5 | `lm-logistic` / `05-logistic-regression` | Sigmoid · log-loss · decision boundary · gradient · odds · separable data | `function-plot`, `boundary-painter` | Logistic regression with GD |
| 6 | `lm-softmax` / `06-softmax-multiclass` | One-vs-rest · softmax · cross-entropy · temperature · multilabel | `function-plot` | Softmax classifier on iris (petal data embedded in the starter code) |
| 7 | `lm-bicycle-project` / `07-bicycle-project` | **Project**, in Colab: bicycle rentals in Washington (731 real days) · broken sensors & leaks · walk-forward validation · simple rules · hinges · confounding & collinearity · weighted least squares · worst days, ranges & costs | `function-plot` | Columns, own weighted ridge, own forecast that beats *like yesterday* |

### B3. Classification Methods (`classification`)

**Src:** ISLP Ch. 4, 8, 9 · Géron Ch. 5–6 · PRML Ch. 7 (SVM maths).

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `cl-knn` / `01-k-nearest-neighbors` | Distance-based prediction · choosing *k* · curse of dimensionality · scaling · weighted votes | `boundary-painter`, `function-plot`, `unit-ball`, `loss` | kNN from scratch |
| 2 | `cl-naive-bayes` / `02-naive-bayes` | Bayes for classification · independence assumption · text classification · smoothing · Gaussian naive Bayes | `function-plot`, `threshold-slider` | Naive Bayes spam filter |
| 3 | `cl-svm-margin` / `03-svm-maximum-margin` | Margin · hard-margin SVM · support vectors · dual problem | `function-plot`, `constraint-plot` | Hard-margin SVM from scratch: find the support vectors |
| 4 | `cl-svm-soft-kernels` / `04-soft-margin-and-kernels` | Soft margin & C · kernel trick · RBF & polynomial kernels · hinge loss | `boundary-painter`, `function-plot` | Compare kernels on moons data |
| 5 | `cl-decision-trees` / `05-decision-trees` | Splits · Gini & entropy · depth & overfitting · interpretability · regression trees | `tree-viewer`, `boundary-painter`, `function-plot`, `loss` | Decision stump, then a tree, from scratch |
| 6 | `cl-generative-lda` / `06-generative-vs-discriminative-lda` | Portraits vs. lines · LDA with one feature: border, shares, the hidden sigmoid · pooled covariance and Mahalanobis distance · QDA and shrinkage · LDA as a projection (Fisher) · outliers, and an honest comparison | `function-plot`, `geometry` | LDA and QDA with shrinkage from scratch, Fisher's direction, and spotting strangers |
| 7 | `cl-neighbours` / `07-fast-neighbour-search` | The bill for brute force · KD-tree and ball tree · why trees fail in many dimensions · approximate search and recall@k: LSH, piles (IVF), graphs and HNSW · vector databases | `geometry`, `distribution`, `function-plot` | KD-tree, LSH and a graph search from scratch |

### B4. Ensemble Methods (`ensembles`)

**Src:** ISLP Ch. 8 · Géron Ch. 7.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `en-bagging-rf` / `01-bagging-random-forests` | Bootstrap · bagging · random forests · out-of-bag error · feature importance | `function-plot`, `loss`, `boundary-painter` | Random forest vs one tree |
| 2 | `en-boosting` / `02-adaboost-and-boosting` | Weak learners · AdaBoost weights · sequential correction · exponential loss | `function-plot`, `loss` | AdaBoost with stumps |
| 3 | `en-gradient-boosting` / `03-gradient-boosting` | Fitting residuals · learning rate & trees · XGBoost/LightGBM in practice · other losses · early stopping | `loss`, `function-plot` | Gradient boosting by hand (residual fitting) |
| 4 | `en-stacking` / `04-voting-and-stacking` | Hard/soft voting · stacking · out-of-fold predictions · when ensembles help | `function-plot`, `boundary-painter`, `pipeline` | Stack 3 models |

### B5. Unsupervised Learning (`unsupervised`)

**Src:** ISLP Ch. 12 · Géron Ch. 8–9 · MML Ch. 10–11.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `un-kmeans` / `01-k-means` | Clustering objective · Lloyd's algorithm · choosing *k* (elbow, silhouette) · k-means++ | `cluster-animator`, `function-plot` | k-means from scratch |
| 2 | `un-gmm-em` / `02-gaussian-mixtures-em` | Soft clustering · GMM · Expectation–Maximization · BIC | `function-plot`, `cluster-animator` | EM for a 1D two-component GMM |
| 3 | `un-pca` / `03-principal-component-analysis` | Variance maximization · PCA through eigendecomposition/SVD · explained variance · reconstruction | `function-plot` | PCA from scratch on digits |
| 4 | `un-manifold` / `04-t-sne-and-umap` | Nonlinear structure · t-SNE & UMAP intuition · pitfalls of reading the plots | `function-plot` | Compare PCA vs t-SNE embeddings |
| 5 | `un-anomaly` / `05-anomaly-detection` | Density-based detection · isolation forest · thresholds · false alarms | `function-plot`, `threshold-slider` | Detect outliers in sensor data |
| 6 | `un-dbscan-hierarchical` / `06-dbscan-and-hierarchical-clustering` | DBSCAN as spreading news: core, border, noise · choosing ε with the k-distance curve · agglomerative clustering, dendrograms and where to cut · single, complete, average and Ward linkage · a fair test of six methods, and the silhouette trap · HDBSCAN | `geometry`, `simulation`, `playground`, `comparator` | Roles and k-distances, DBSCAN, and agglomerative clustering with three linkages from scratch |

### B6. Practical ML (`practical-ml`)

**Src:** Géron Ch. 2 & appendix · sklearn docs.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `pm-feature-engineering` / `01-feature-engineering-scaling` | Scaling (standard/min-max) · encoding categoricals · feature creation · target encoding | `function-plot`, `pipeline` | Prepare a messy table |
| 2 | `pm-missing-data` / `02-missing-data` | Missingness types · imputation strategies · indicator features | `function-plot` | Compare imputers |
| 3 | `pm-pipelines` / `03-sklearn-pipelines` | `Pipeline`, `ColumnTransformer` · avoiding leakage · reproducibility | pipeline | Build a full sklearn pipeline |
| 4 | `pm-imbalanced` / `04-imbalanced-data` | Why accuracy lies · class weights · resampling · threshold moving | `threshold-slider` | Fix a fraud classifier |
| 5 | `pm-tuning` / `05-hyperparameter-tuning` | Grid vs random search · nested CV · early stopping | `comparator` | Tune a model with `RandomizedSearchCV` |
| 6 | `pm-capstone` / `06-end-to-end-project` | Problem → data → baseline → model → evaluation → write-up | pipeline | Full house-price project (graded tests on the final metric) |

### B7. Applied Machine Learning (`applied-ml`)

**Src:** Géron Ch. 2 & 13 · Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* · Huyen, *Designing Machine Learning Systems*. What real projects need beyond the model.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `ap-text` / `01-text-features` | Tokens and vocabulary · document-term matrix · TF-IDF · search with the cosine · word pairs and letter pieces · limits | `grid`, `function-plot` | A search engine and a classifier for a guest book |
| 2 | `ap-selection` / `02-feature-selection` | Filter, wrapper and embedded methods · mutual information · RFE and forward selection · permutation importance · stability · the selection leak | `function-plot` | Four ways to choose features, tested honestly |
| 3 | `ap-time-series` / `03-time-series` | Trend, season, rest · autocorrelation · stationarity and differencing · lag features · walk-forward validation | `function-plot`, `loss` | Decompose a series and build lag features without a leak |
| 4 | `ap-forecasting` / `04-forecasting` | Naive baselines · exponential smoothing · ARIMA idea · recursive and direct forecasts · MASE · intervals | `function-plot`, `loss` | Beat the seasonal naive forecast |
| 5 | `ap-system-design` / `05-ml-system-design` | From a wish to a task · metrics on four levels · baselines · batch or online · latency and cost · rollout | `pipeline`, `function-plot` | A design checker with a cost model |
| 6 | `ap-monitoring` / `06-monitoring-and-drift` | Data, label and concept drift · PSI and KS · delayed labels · alarms · retraining | `distribution`, `function-plot` | A drift monitor for a stream |
| 7 | `ap-feature-store` / `07-feature-stores-and-skew` | Training-serving skew · point-in-time joins · freshness · feature stores · versions | `pipeline` | A small feature store with a time machine |

---

## Part C: Deep Learning Foundations

*Goal: the architecture of neural networks.*

**Code note:** PyTorch does **not** run in Pyodide. Two options:
- **C1–C2:** build networks **in NumPy from scratch**. This works in the browser and is better for learning.
- **C3 (PyTorch):** decided: the code runs in Google Colab or Kaggle (`notebooks/`, block type `notebook-code`). The page shows each program with a question and its hidden output. Practice and Apply are solved in the notebook, whose tests print an output (a sentence, a small picture, a result) that the learner pastes on the page.

### C1. Neural Network Basics (`neural-networks`)

**Src:** Goodfellow Ch. 6 · Géron Ch. 10.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `nn-perceptron` / `01-perceptron` | One neuron, AND/OR · perceptron rule by hand · convergence theorem · XOR problem · two layers by hand · why the step must become smooth | `function-plot`, `boundary-painter`, `nn-playground` | Perceptron from scratch, averaged perceptron, XOR with two layers |
| 2 | `nn-mlp` / `02-multilayer-perceptron` | Layers and shapes · forward pass by hand, then with matrices · batches · counting parameters | `graph` (network topology), `nn-playground` | Forward pass of a network in NumPy |
| 3 | `nn-activations` / `03-activation-functions` | Sigmoid, tanh, ReLU, GELU · saturation · why nonlinearity is needed | `function-plot` | Implement activations and their derivatives |
| 4 | `nn-universal` / `04-why-hidden-layers-work` | Bumps from two neurons · universal approximation (intuition) · width vs depth · folding space | `function-plot`, `nn-playground` | Approximate a curve with hand-built bumps |
| 5 | `nn-losses` / `05-loss-functions` | MSE vs cross-entropy · softmax + CE · loss as negative log-likelihood | `function-plot` | Stable softmax-cross-entropy |
| 6 | `nn-backprop` / `06-backpropagation-by-hand` | Chain rule on one neuron, then two layers · who is to blame? · every number by hand | `computation-graph` | Backprop for a 2-2-1 network, checked numerically |
| 7 | `nn-backprop-matrices` / `07-backpropagation-with-matrices` | Delta rule per layer · shapes · batches · cost of forward and backward pass | `computation-graph` | Backprop for any number of layers |
| 8 | `nn-train` / `08-training-a-network` | Training loop · mini-batches · gradient checking · XOR and real digits from scratch | `nn-playground`, `loss` | Train a network on XOR and on small images |

### C2. Training Deep Networks (`training-deep-nets`)

**Src:** Goodfellow Ch. 7–8 · Géron Ch. 11.

| # | Chapter | Subtopics |
|---|---------|-----------|
| 1 | `td-initialization` / `01-weight-initialization` | Signals through many layers · symmetry · Xavier & He · bias of the last layer · orthogonal and data-driven starts |
| 2 | `td-optimizers-1` / `02-momentum-and-rmsprop` | Momentum · AdaGrad · RMSProp |
| 3 | `td-optimizers-2` / `03-adam-and-adamw` | Adam · bias correction · AdamW · which one when |
| 4 | `td-lr-schedules` / `04-learning-rate-schedules` | Step decay · cosine · warmup · range test |
| 5 | `td-regularization` / `05-regularization` | Weight decay · dropout · early stopping · augmentation |
| 6 | `td-batch-norm` / `06-batch-normalization` | Forward, backward, training and test mode |
| 7 | `td-layer-norm` / `07-layer-norm-and-rmsnorm` | Layer norm · RMSNorm · which one when |
| 8 | `td-residual` / `08-residual-connections` | Why very deep networks need shortcuts |
| 9 | `td-debugging` / `09-debugging-training` | Overfit one batch · curves · gradient norms · common bugs |
| 10 | `td-framework` / `10-build-your-own-framework` | Layers, optimizers and a training loop as a small library |

### C3. PyTorch (`pytorch-practice`)

**Src:** *Deep Learning with PyTorch* Ch. 3–8 · the PyTorch documentation. The code runs in a Colab notebook (`notebooks/`), because PyTorch doesn't run in the browser.

| # | Chapter | Subtopics |
|---|---------|-----------|
| 1 | `pt-tensors` / `01-tensors-and-autograd` | Tensors · dtypes and devices · views · autograd |
| 2 | `pt-modules` / `02-nn-module` | `nn.Module` · parameters · `state_dict` |
| 3 | `pt-data` / `03-datasets-and-dataloaders` | `Dataset` · `DataLoader` · transforms |
| 4 | `pt-training-loop` / `04-the-training-loop` | The loop · evaluation mode · metrics |
| 5 | `pt-gpu-saving` / `05-gpu-saving-loading` | Devices · checkpoints · seeds |
| 6 | `pt-faster` / `06-faster-training` | Mixed precision · accumulation · `torch.compile` |
| 7 | `pt-jax` / `07-jax` | The same ideas in JAX |
| 8 | `pt-project` / `08-final-project` | A complete project |

---

## Part D: Language

*Goal: everything that computers do with text, from cleaning it to a search engine and an assistant.* It covers phase 5 of aiengineeringfromscratch.com (29 lessons) completely, and goes deeper in many places.

**Code note:** the same as in Part C. If a chapter can be understood with NumPy, it runs in the browser. Training with real texts, and ready-made models, run in Colab. "browser + Colab" means: the idea by hand on the page, and the large version in the notebook.

**Language note:** the explanations are in simple English. But language isn't only English: wherever it fits, use a second example in Hindi (Devanagari) or mixed Hindi-English, and say what changes.

### D1. Text and Words (`text-and-words`)

**Src:** SLP3, the chapters on regular expressions and tokens, n-gram models, naive Bayes and sentiment, vector semantics · Mikolov et al. 2013 · Pennington et al. 2014 · Bojanowski et al. 2017 · Sennrich et al. 2016 · Kudo 2018 · Blei et al. 2003.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `tw-cleaning` / `01-cleaning-text` | Characters, Unicode and bytes (why `é` may be one character or two; emoji; Devanagari) · normalising · regular expressions · splitting into words and sentences, and where it fails (`Dr.`, `U.S.A.`, links, hashtags) · stemming (Porter, in steps) vs lemmatising · edit distance by hand with a table · spelling correction · when cleaning *harms* | browser | `grid` (edit-distance table) | Tokenizer that survives nasty test texts, edit distance, a spelling corrector | 5·01 |
| 2 | `tw-ngrams` / `02-n-gram-language-models` | What a language model is · from Markov chains (A7.8) to trigrams · the zero problem · Laplace, interpolation, backoff, absolute discounting, Kneser–Ney with a pencil · cross-entropy and perplexity, and what makes two perplexities comparable · writing texts, temperature · unknown words | browser | `distribution`, `graph` | Trigram model with Kneser–Ney; judge it by perplexity, and let it write | 5·16 |
| 3 | `tw-sentiment` / `03-sentiment-and-honest-labels` | Short refresher of TF-IDF and naive Bayes (B7.1, B3.2; don't teach them again) · negation, irony, *good for the price* · sentiment per aspect · labels: two people disagree, Cohen's kappa · writing instructions for labelling · error analysis with a list of error types · slices · a model that learned the wrong thing (shortcut words) | browser | `comparator`, `threshold-slider` | Classifier with negation, kappa, and a report of errors by type | 5·05 (and 5·02) |
| 4 | `tw-word2vec` / `04-word2vec` | *You shall know a word by the company it keeps* · from counting to predicting · skip-gram and CBOW · why the full softmax is too expensive · negative sampling, its loss and its gradient by hand · frequent words, window size · nearest neighbours, analogies and why they're fragile · word2vec as a hidden matrix factorisation (A3.6) | browser | `geometry`, `distribution` | Skip-gram with negative sampling from scratch, on a small text | 5·03 |
| 5 | `tw-vectors` / `05-glove-fasttext-and-bias` | GloVe: a weighted least-squares problem on the co-occurrence table · fastText: words from pieces, unknown and misspelled words · which vectors for which task · judging vectors: inside (similarity) and outside (a task) · bias in word vectors: measure it, why removing it is hard · one vector for *bank*: the limit of fixed vectors | browser + Colab | `geometry` | GloVe loss and step; fastText pieces; a bias measurement | 5·04 |
| 6 | `tw-subword` / `06-subword-tokenizers` | Why words are too many, and characters too few · BPE: learn and apply, by hand · bytes instead of characters · WordPiece · Unigram with Viterbi · SentencePiece · vocabulary size as a trade-off · the price for other languages (Hindi needs more tokens than English) · traps: spaces, numbers, a changed tokenizer, strange tokens | browser + Colab | `tree-viewer` or `grid` | A byte-level BPE tokenizer: learn, encode, decode without loss | 5·19, 5·04 |
| 7 | `tw-topics` / `07-topic-models` | Grouping documents without labels · LDA as a story of how a text comes into being · Gibbs sampling by hand for a tiny example (A7.3) · NMF · how many topics? coherence, and reading them yourself · the modern way: embed, shrink, cluster, name (B5.4, B5.6) · when topics are only an illusion | browser + Colab | `distribution`, `cluster-animator` | LDA with collapsed Gibbs sampling; compare with NMF | 5·15 |
| 8 | `tw-project` / `08-project-text-classifier` | **Project** with real texts: question, looking for duplicates and wrong labels, an honest split (same author, same day), the simplest rule, TF-IDF + logistic regression, word vectors, error analysis, costs, report. The simple model is hard to beat: say so | Colab | – | Beat the baseline, and write the report | New |

### D2. Networks That Read and Write (`sequence-models`)

**Src:** Goodfellow Ch. 10 · SLP3, the chapters on RNNs and LSTMs, and on machine translation · Kim 2014 · Hochreiter, Schmidhuber 1997 · Cho et al. 2014 · Sutskever et al. 2014 · Bahdanau et al. 2015 · Luong et al. 2015 · Holtzman et al. 2020 · Papineni et al. 2002 · Popović 2015.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `sq-textcnn` / `01-convolutions-for-text` | A detector for three words that slides over the sentence · 1-D convolution by hand · several widths · max-over-time pooling · padding, and why it must not count · dropout · what the filters have learned · far apart = not seen. *No images needed: everything about convolution that's necessary is explained here* | browser + Colab | `conv-stepper` (or `grid`) | TextCNN forward pass; then train it in PyTorch | 5·08 |
| 2 | `sq-rnn` / `02-recurrent-networks` | A network with a memory · the cell with numbers, step by step · the same weights at each step · unrolling · one answer at the end, or one per word · shapes `(time, batch, features)` · a next-character model by hand | browser | `unroll-viewer` | RNN forward pass and a small next-character model | 5·08 |
| 3 | `sq-bptt` / `03-backpropagation-through-time` | Blame travels back through time, every number by hand · a product of many Jacobians (A4.5, A7.5): vanishing and exploding · measure how far the memory reaches · clipping · truncated BPTT · orthogonal start (C2.1) | browser | `unroll-viewer`, `computation-graph` | BPTT from scratch, checked numerically; a plot of the gradient over time | **New** |
| 4 | `sq-lstm` / `04-lstm-and-gru` | The cell state as a road without traffic lights (C2.8) · forget, input and output gate by hand · why the gradient survives · bias of the forget gate · GRU · which one when · task: remember something for 50 steps, RNN vs LSTM | browser | `unroll-viewer` | LSTM and GRU cell with forward and backward pass | 5·08 |
| 5 | `sq-rnn-pytorch` / `05-rnns-in-practice` | `nn.LSTM`, its outputs, and the mistakes everybody makes with them · padding, packing, masks · sorting into buckets · reading in both directions, and when this is cheating · several layers · last state, mean or maximum? · a character model that writes | Colab | `tensor-shape` | Sentiment with a BiLSTM against TextCNN and TF-IDF: same data, honest table | 5·08 |
| 6 | `sq-seq2seq` / `06-sequence-to-sequence` | Encoder and decoder · start and end signs · teacher forcing · the loss with padding · exposure bias, scheduled sampling · the bottleneck: measure how accuracy falls with length | Colab | `pipeline` | A model that reverses or normalises dates; accuracy by length | 5·09 |
| 7 | `sq-decoding` / `07-choosing-the-next-word` | Greedy and its mistakes · beam search by hand · length penalty · why the most probable text is boring · temperature, top-k, top-p, min-p (A7.3) · repetition · which one for translation, which one for stories · reproducible results | browser | `tree-viewer`, `distribution` | Beam search and the sampling methods for any model | **New** (parts in 5·09, 7·07) |
| 8 | `sq-attention` / `08-attention` | Look back instead of remembering · score, softmax, mixture, with numbers · additive (Bahdanau), dot and general (Luong) · shapes · mask the padding · the alignment table · query, key, value as names for what you already have · attention weights aren't an explanation | browser + Colab | `attention-viewer` | Attention with a mask; put it into the model of chapter 6, and show that the bottleneck is gone | 5·10 |
| 9 | `sq-translation` / `09-machine-translation` | Pairs of sentences, and dirt in them · subwords for two languages · BLEU and chrF by hand, and what they don't see · a comparison with an uncertainty (bootstrap) · what goes wrong: names, numbers, invented sentences, wrong language · rare languages, back-translation · a ready-made model as a comparison | Colab | `comparator` | BLEU and chrF from scratch; find the worst translations in a list | 5·11 |
| 10 | `sq-project` / `10-project-translator` | **Project:** your own small translator with attention, on real sentence pairs. Split without near-duplicates, baseline (dictionary, word by word), training, decoding, error analysis, comparison with a ready-made model, report | Colab | – | Beat the dictionary in chrF | New |

### D3. Structure in Sentences (`sentence-structure`)

**Src:** SLP3, the chapters on sequence labelling, dependency parsing, coreference, and information extraction · Lafferty et al. 2001 · Lample et al. 2016 · Lee et al. 2017 · Chen, Manning 2014.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `st-pos` / `01-word-classes-and-viterbi` | Noun or verb? · *always the most frequent class* is a strong baseline · hidden Markov models: two tables · Viterbi by hand, and why trying out all the paths is hopeless · forward algorithm · unknown words · other languages: Universal Dependencies | browser | `graph`, `grid` | HMM tagger with Viterbi in log space | 5·07 |
| 2 | `st-parsing` / `02-dependency-parsing` | Who does what to whom · trees, heads and relations · constituency in short · the stack machine: shift, left, right, by hand · a classifier that chooses the next step · UAS and LAS · sentences with two meanings · what parsing is still used for | browser + Colab | `tree-viewer` | Transition-based parser, with a learned choice | 5·07 |
| 3 | `st-ner` / `03-finding-names` | People, places, dates · BIO and BILOU, and back to spans · rules and lists first · features of a word · F1 for whole names, and why accuracy lies · partly right · names inside names · a list of names in the training data: does it learn, or remember? | browser | `comparator` | Convert spans ↔ BIO, entity F1, a feature-based tagger | 5·06 |
| 4 | `st-crf` / `04-conditional-random-fields` | Why *I-PERSON* can't follow *O* · scores for a whole path · the partition function with the forward algorithm, by hand · loss and its gradient · Viterbi again · CRF vs HMM (B3.6: discriminative vs generative) · BiLSTM-CRF in PyTorch | browser + Colab | `graph`, `computation-graph` | CRF loss from scratch, checked against all the paths of a tiny example; then BiLSTM-CRF | 5·06 (there only a sketch) |
| 5 | `st-coref` / `05-who-is-she` | Mentions and clusters · rules for pronouns · mention pairs, ranking, spans · measures: MUC, B³, CEAF, and their mean · hard cases, and bias with professions (WinoBias) · across long texts | browser + Colab | `graph` | Rule-based resolver and the B³ measure; look at the errors of a ready-made model | 5·24 |
| 6 | `st-linking` / `06-entity-linking` | Which Paris? · index of names · candidates, and why their recall is the ceiling · frequency and context · vectors for the descriptions · NIL: not in the list · the same person in two databases (duplicates in real company data) | browser | `pipeline` | Candidates + context; measure both halves separately | 5·25 |
| 7 | `st-relations` / `07-relations-and-knowledge-graphs` | Triples · patterns, classifiers, generated triples · distant supervision and its noise · a fixed list of relations or open · canonical names · where does each fact come from? · a small graph, questions over two edges (A7.7) · contradictions and dates | browser + Colab | `graph` | Extract, clean and query triples, each with its source | 5·26 |
| 8 | `st-project` / `08-project-knowledge-graph` | **Project:** from real articles to a graph that answers questions. Names → links → relations, the error of the whole chain and not only of its parts, a sample checked by hand, report | Colab | – | Precision on a hand-checked sample, with its range | New |

### D4. Finding and Understanding (`language-understanding`)

**Src:** *Introduction to Information Retrieval* (Manning, Raghavan, Schütze, free online) · SLP3, the chapters on question answering and retrieval · Robertson, Zaragoza 2009 · Reimers, Gurevych 2019 · Karpukhin et al. 2020 · Lewis et al. 2020 · Kusupati et al. 2022 · Conneau et al. 2020.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `lu-pretrained` / `01-pretrained-models-as-a-tool` | **The bridge.** One vector per word *in its sentence*: two meanings of *bank* · from ELMo to BERT, as a story · what goes in and what comes out: tokenizer, ids, mask, vectors · use it frozen: vectors + logistic regression · mean or first vector? · reading a model card: licence, language, size, date · speed and memory · *How it works inside: Part E* | Colab | `pipeline`, `geometry` | Frozen vectors + logistic regression against TF-IDF on few examples | **New** |
| 2 | `lu-nli` / `02-does-it-follow` | Entailment, contradiction, neutral · it isn't logic · a model that only reads the second sentence: shortcuts in the data · zero-shot classification with a sentence template, and how much the wording matters · checking claims against a source | Colab | `comparator` | Zero-shot classifier; test the shortcuts | 5·21 |
| 3 | `lu-search` / `03-search-engines` | Inverted index · from TF-IDF to BM25, each part with a picture · typing errors, synonyms · judging a list: precision@k, recall@k, MRR, nDCG by hand · who decides what's relevant? pooling · speed | browser | `function-plot`, `comparator` | BM25 with an inverted index, and all four measures | 5·14 |
| 4 | `lu-dense` / `04-search-by-meaning` | Two encoders · nearest neighbours fast (B3.7) · where vectors fail: numbers, names, *not* · combining lists: reciprocal rank fusion by hand · reading pairs again: cross-encoder · a pipeline with a time budget | browser + Colab | `geometry`, `pipeline` | Hybrid search with RRF and reranking; a table of what each step brings | 5·14 |
| 5 | `lu-embedding-models` / `05-how-embedding-models-are-trained` | Pairs that belong together · contrastive loss (InfoNCE) and temperature, by hand · hard negatives, and false ones · large batches · question and answer aren't alike: asymmetric · shorten vectors (Matryoshka) · sparse and multi-vector models · leaderboards (MTEB), and why you measure on your own data · fine-tuning with a few hundred pairs | browser + Colab | `geometry`, `grid` | InfoNCE with its gradient; fine-tune a small model, and measure before and after | 5·22 |
| 6 | `lu-summaries` / `06-summaries` | Choose sentences or write new ones · the first three sentences are a strong baseline · TextRank (A7.7) · a ready-made model · ROUGE by hand, and what it doesn't see · invented facts: find them with entailment and names · long texts | browser + Colab | `graph`, `comparator` | TextRank and ROUGE from scratch; a check for invented names and numbers | 5·12 |
| 7 | `lu-qa` / `07-question-answering` | Find the place in the text: start and end · exact match and F1 · questions without an answer: when should it say *I don't know*? a threshold with costs (B1.6) · first search, then read · where does the error come from? | Colab | `pipeline`, `threshold-slider` | Search + read, with a limit for *I don't know*; split the error between the two halves | 5·13 |
| 8 | `lu-rag` / `08-chunks-and-a-first-rag` | Cutting documents: fixed, recursive, by meaning, with the whole document behind it, with context added · overlap · tables and headings · a small generating model that only answers from the chunks · sources for each sentence · four questions for judging: was it found, was it used, is it covered, does it answer? · a hand-made test set of 30 questions · instructions hidden in a document (a first look) | Colab | `pipeline` | Compare three ways of cutting on your own test set | 5·23 (and parts of 5·13, 5·27) |
| 9 | `lu-multilingual` / `09-many-languages` | One model, a hundred languages · a shared space · learn in English, use in Hindi: zero-shot and few-shot · which language to learn from? · scripts, transliteration, mixed *Hinglish* · the price per token (D1.6) · language identification · judge each language on its own · data with no people behind them | Colab | `comparator`, `geometry` | Cross-lingual search English ↔ Hindi; a table per language | 5·18 |
| 10 | `lu-project` / `10-project-search-engine` | **Project:** search and answers for real documents. Cut, index, hybrid search, answer with sources, *I don't know*, a test set made by yourself, measure each part, costs, report | Colab | – | Beat BM25 on your own test set, or show honestly that you can't | New |

### D5. Conversation (`conversation`)

**Src:** SLP3, the chapter on chatbots and dialogue systems · Budzianowski et al. 2018 (MultiWOZ) · Willard, Louf 2023 (constrained decoding).

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `cv-chatbots` / `01-chatbots` | From ELIZA to today, and what each step could and couldn't do · rules and patterns · intents · ready-made answers, found by search · generated answers · a router: simple things by rule, and the rest with care · handing over to a person · what goes wrong, and prompt injection in short | browser + Colab | `pipeline` | A bot with rules, search, and a polite way out; 40 test conversations | 5·17 |
| 2 | `cv-state` / `02-what-was-said` | Slots, values, domains · corrections (*no, make it seven*), and hints across turns · rules vs a model · joint goal accuracy, and why it's so strict · a list of allowed values or open · confirm or ask again? costs | browser | `graph`, `comparator` | State tracker with corrections; joint goal accuracy | 5·29 |
| 3 | `cv-constrained` / `03-outputs-that-are-always-valid` | *Please answer in JSON* isn't enough · forbid the wrong tokens before drawing · from a regular expression to a machine with states · tokens don't fit characters · nested brackets need a stack · the order of the fields matters · when a constraint makes the answer worse · valid isn't right. *Works with the n-gram or character model from D1/D2, so no large model is needed* | browser + Colab | `graph`, `distribution` | A sampler that can only write valid outputs, for any model | 5·20 |
| 4 | `cv-project` / `04-project-booking-assistant` | **Project:** an assistant that books a table. Understand, remember, ask, confirm, and hand over valid data. Judge it with conversations it has never seen, including rude, unclear and contradictory ones | browser + Colab | – | A share of bookings that are completely right, with its range | New |

### Where each lesson of phase 5 went

| Lesson | Here | Lesson | Here | Lesson | Here |
|---|---|---|---|---|---|
| 01 Text processing | D1.1 | 11 Machine translation | D2.9 | 21 Entailment | D4.2 |
| 02 Bag of words, TF-IDF | already in B7.1, refreshed in D1.3 | 12 Summarization | D4.6 | 22 Embedding models | D4.5 |
| 03 Word2vec | D1.4 | 13 Question answering | D4.7 | 23 Chunking for RAG | D4.8 |
| 04 GloVe, fastText, subwords | D1.5, D1.6 | 14 Information retrieval | D4.3, D4.4 | 24 Coreference | D3.5 |
| 05 Sentiment | D1.3 | 15 Topic models | D1.7 | 25 Entity linking | D3.6 |
| 06 Names | D3.3, D3.4 | 16 Text generation before transformers | D1.2 | 26 Relations, knowledge graphs | D3.7 |
| 07 Word classes, parsing | D3.1, D3.2 | 17 Chatbots | D5.1 | 27 LLM evaluation | LLM part (a first look in D4.8) |
| 08 CNNs and RNNs for text | D2.1 to D2.5 | 18 Multilingual | D4.9 | 28 Long-context evaluation | LLM part |
| 09 Sequence to sequence | D2.6 | 19 Subword tokenization | D1.6 | 29 Dialogue state | D5.2 |
| 10 Attention | D2.8 | 20 Structured outputs | D5.3 | | |

---

## Part E: Transformers

*Goal: understand every part of a transformer, train one yourself, and know why the large ones are fast.* It covers phase 7 of the site (16 lessons) except for vision transformers (7·09) and Whisper (7·10), which belong to the later parts on vision and on speech.

**Code note:** small transformers can be calculated in the browser. Training runs in Colab, on the free GPU. Plan each training so that it takes less than about 15 minutes there, and test this before writing the chapter.

### E1. Inside the Transformer (`transformer-core`)

**Src:** Vaswani et al. 2017 · Su et al. 2021 (RoPE) · Press et al. 2022 (ALiBi) · Shazeer 2020 (SwiGLU) · Xiong et al. 2020 (norm before or after) · Olsson et al. 2022 (induction heads) · SLP3, the chapter on transformers.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `tf-why` / `01-why-no-recurrence` | Step by step or all at once: serial depth · attention within one sentence · what it costs: $n^2$ · what's lost: order and nearness · measure RNN against attention at different lengths · state-space models in short | browser + Colab | `attention-viewer`, `function-plot` | Count and measure operations; find the length at which things change | 7·01 |
| 2 | `tf-self-attention` / `02-self-attention-by-hand` | Queries, keys, values as three views of the same word · one sentence, all numbers by hand · then as matrices · why divide by $\sqrt{d}$: variance of a dot product (A5.5, C2.1) · gradient through the softmax · the order of the words doesn't matter: prove it | browser | `attention-viewer`, `computation-graph` | Self-attention with forward and backward pass | 7·02 |
| 3 | `tf-heads` / `03-masks-and-many-heads` | Don't look into the future: the causal mask · mask the padding · several heads: split, attend, join · shapes without tears · what single heads do, induction heads · heads that can be removed | browser | `attention-viewer`, `tensor-shape` | Multi-head attention with both masks, compared with PyTorch | 7·03, 7·07 |
| 4 | `tf-positions` / `04-positions` | Sines and cosines (A7.5) · learned positions · RoPE: turn by an angle, by hand · why only the distance counts · ALiBi · longer than in training: what breaks, and how scaling helps | browser | `function-plot`, `geometry`, `grid` | Sine positions, RoPE and ALiBi; show the property of the distance | 7·04 |
| 5 | `tf-block` / `05-the-transformer-block` | The small network after it, and why four times as wide · SwiGLU · residuals, norm before or after (C2.7, C2.8) · RMSNorm · counting parameters and calculations · the modern block, part by part | browser + Colab | `graph`, `tensor-shape` | One block from scratch, and a parameter calculator that fits real models | 7·05 |
| 6 | `tf-encoder-decoder` / `06-encoder-and-decoder` | The whole model of 2017 · cross-attention: queries from here, keys from there · one pass in training, word by word in use · three kinds of masks · follow one sentence through all the shapes | Colab | `pipeline`, `attention-viewer` | Assemble the whole model; test it with a copying task | 7·05 |
| 7 | `tf-training` / `07-training-a-transformer` | Warmup, and what happens without it (C2.4) · shared weights for input and output · label smoothing · batches by number of tokens · mixed precision (C3.6) · the ten most frequent mistakes, found in broken code · overfit one batch first (C2.9) | Colab | – | Repair a transformer with five bugs | **New** |
| 8 | `tf-project` / `08-project-translator-again` | **Project:** the translator of D2.10 once more, now with a transformer. Same data, same test, comparable size. What's better, what does it cost, and is the difference more than chance? | Colab | – | Beat your own model from Part D | New |

### E2. Three Families of Models (`model-families`)

**Src:** Devlin et al. 2019 · Radford et al. 2018, 2019 · Brown et al. 2020 · Raffel et al. 2020 · Lewis et al. 2020 (BART) · Hu et al. 2022 (LoRA) · Kaplan et al. 2020 · Hoffmann et al. 2022 · Schaeffer et al. 2023 · Jain, Wallace 2019.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `fm-bert` / `01-bert` | Fill in the gaps · which words are hidden, and the 80/10/10 rule · reading in both directions · [CLS] and [SEP] · what was dropped later · modern encoders · when an encoder is still the right choice | Colab | `attention-viewer`, `distribution` | Masking rules with tests; a tiny BERT on a small text | 7·06 |
| 2 | `fm-fine-tuning` / `02-fine-tuning` | A new head · which layers learn, and how fast · forgetting · few examples, and how much the random start decides · LoRA by hand: two thin matrices (A3.6) · against TF-IDF and frozen vectors: when is it worth it? | Colab | `comparator` | Fine-tune with and without LoRA; a table with five random starts | 7·06 (and a first look at 11·08) |
| 3 | `fm-gpt` / `03-gpt` | Only the next word · one sentence, many exercises at once · shifting by one · training in parallel, writing one by one · in-context learning, shown with a small model · sampling (D2.7) · what made the recipe so successful | Colab | `attention-viewer`, `distribution` | Causal model with loss and sampling, compared with a ready-made one | 7·07 |
| 4 | `fm-t5-bart` / `04-t5-and-bart` | Everything is text in, text out · hide spans, hide and shuffle sentences · prefix for the task · encoder, decoder or both: a table for choosing | Colab | `pipeline`, `comparator` | Span corruption and its way back; fine-tune a small T5 | 7·08 |
| 5 | `fm-scaling` / `05-scaling-laws` | Straight lines on logarithmic paper · parameters, data, compute · fit a power law yourself (B2.1) · the Chinchilla rule, and why many models ignore it · does something appear suddenly, or is it the measure? · what one training costs, in money and energy | browser | `function-plot`, `scatter-fit` | Fit a law to measured losses, predict, and give a range | 7·13 |
| 6 | `fm-inside` / `06-looking-inside` | What do the layers know? probing, and its traps · attention as an explanation: an experiment against it (D2.8) · switch off a head · read the answer layer by layer (logit lens) · what one may conclude | Colab | `attention-viewer`, `grid` | Find the induction head in a small model, and prove it by switching it off | **New** |
| 7 | `fm-project` / `07-project-your-own-gpt` | **Project:** your own small GPT, from the tokenizer (D1.6) to the finished text. Data, model, training, validation, sampling, a model card | Colab | – | A validation loss below a limit; texts that can be read | 7·14 |

### E3. Fast and Large (`efficient-transformers`)

**Src:** Dao et al. 2022 (Flash Attention) · Shazeer 2019 (MQA) · Ainslie et al. 2023 (GQA) · Beltagy et al. 2020 · Shazeer et al. 2017 and Fedus et al. 2022 (mixture of experts) · Leviathan et al. 2023 (speculative decoding) · Kwon et al. 2023 (paged attention). This field moves quickly: check the newest state on the day of writing.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `ef-kv-cache` / `01-the-kv-cache` | Writing word by word repeats the same work · keep keys and values, by hand · reading the prompt and writing are two different things · how much memory: a formula, and real models · the same beginning for many requests | browser + Colab | `attention-viewer`, `function-plot` | A cache that gives exactly the same answers, and a memory calculator | 7·12 |
| 2 | `ef-shared-keys` / `02-fewer-keys-and-values` | One set for all the heads (MQA), for groups (GQA), squeezed (MLA) · memory against quality · convert one into the other | browser + Colab | `tensor-shape`, `comparator` | GQA with the cases MHA and MQA as its two ends | 7·03, 7·12 |
| 3 | `ef-attention-variants` / `03-faster-and-sparser-attention` | The same numbers with less traffic: Flash Attention · windows, and how far one still sees after several layers · local + strided · sparse by design · differential attention · the first token as a drain · mixing layer types | browser + Colab | `grid`, `attention-viewer` | Masks for four variants; softmax in tiles, exactly equal | 7·12, 7·15 |
| 4 | `ef-moe` / `04-mixture-of-experts` | Not every weight works for every word · the router, top-k · some experts are always full: balancing · shared and small experts · active and stored parameters · what it costs in memory | browser + Colab | `graph`, `distribution` | A router with balancing; the load over time | 7·11 |
| 5 | `ef-speculative` / `05-speculative-decoding` | A small model guesses, and the large one checks · why the result is *exactly* the same distribution: the proof (A7.3: rejection sampling) · acceptance rate and speed-up · guesses without a second model (Medusa, EAGLE) · rolling back the cache | browser + Colab | `distribution`, `function-plot` | Speculative sampling; a statistical test that the distributions are equal (A7.4) | 7·16 |
| 6 | `ef-serving` / `06-many-users-at-once` | Waiting time for the first word, and speed after that · batches that change all the time · memory in pages · the same beginning only once · smaller numbers: quantisation in short · which setting for which promise? | Colab | `simulator`, `pipeline` | A simulated server: compare three strategies with real arrival times | 7·12 (and a first look at 10·12) |
| 7 | `ef-project` / `07-project-make-it-fast` | **Project:** make your GPT from E2.7 as fast as possible without changing its answers. Measure, find the bottleneck, change one thing at a time, and report honestly | Colab | – | A speed-up by a given factor with identical outputs | New |

---

## Part F: Reinforcement Learning

*Goal: learning from rewards, far enough to understand how language models are trained with feedback.* It covers phase 9 of the site (12 lessons). The main path leads to F3. The module F4 is **optional**: interesting, but not needed for anything later.

**Code note:** F1 runs almost completely in the browser, because small worlds fit into tables. From F1.6 on: Colab, with Gymnasium.

### F1. Learning by Trial and Error (`rl-foundations`)

**Src:** SB Ch. 2 to 6, and 9 to 11 · Mnih et al. 2015 · van Hasselt et al. 2016.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `rl-bandits` / `01-bandits` | Ten slot machines: try out or use? · regret · ε-greedy, optimistic start, UCB, Thompson sampling (A5.9) · A/B test against bandit (A5.10) · when the world changes | browser | `simulator`, `distribution` | Four strategies, compared over 1,000 runs | **New** |
| 2 | `rl-mdp` / `02-decisions-in-sequence` | States, actions, rewards, chances · return and discount, by hand · policy · value of a state, value of an action · what is a state? (the Markov property, A7.8) · writing rewards, and how they're misunderstood | browser | `graph`, `grid` | Your own grid world; value of a policy, exactly | 9·01 |
| 3 | `rl-dp` / `03-bellman-and-dynamic-programming` | The Bellman equation with a pencil · judge a policy, improve it, repeat · value iteration · why it always arrives: a contraction · the curse of many states | browser | `grid`, `graph` | Policy iteration and value iteration; count the rounds | 9·02 |
| 4 | `rl-mc` / `04-learning-from-whole-episodes` | Nobody knows the rules: play and take the mean · first visit, every visit · exploration with ε · learn from somebody else's games: importance sampling (A7.3) | browser | `simulator`, `grid` | Monte Carlo control, compared with the exact solution | 9·03 |
| 5 | `rl-td` / `05-learning-from-every-step` | Learn a guess from a guess · TD error by hand · SARSA and Q-learning · the walk along the cliff · expected SARSA, n steps · why maximising makes too optimistic, and double Q-learning | browser | `grid`, `simulator` | Q-learning and SARSA on the cliff; explain the difference | 9·04 |
| 6 | `rl-dqn` / `06-q-learning-with-a-network` | Too many states for a table · linear first, then a network · why it explodes: three things that don't get on together · replay memory · a second, slow network · double DQN · pixels are possible, but not here | Colab | `loss`, `simulator` | DQN for CartPole; switch off each trick once | 9·05 |
| 7 | `rl-project` / `07-project-your-own-game` | **Project:** your own small game or a real decision (a lift, a stock room, a traffic light) as an environment. States, rewards, a simple rule by a person, learn, compare over many random starts, report | browser + Colab | – | Beat the simple rule by more than chance | New |

### F2. Policy Gradients (`policy-gradients`)

**Src:** SB Ch. 13 · Williams 1992 · Schulman et al. 2016 (GAE), 2017 (PPO) · Henderson et al. 2018 (honest experiments).

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `pg-reinforce` / `01-policy-gradients` | Learn the behaviour directly · the logarithm trick, derived slowly (A7.3) · REINFORCE by hand · a baseline takes away noise, and no truth: the proof · only the future counts · entropy · continuous actions | browser + Colab | `computation-graph`, `distribution` | REINFORCE with and without a baseline; measure the noise | 9·06 |
| 2 | `pg-actor-critic` / `02-actor-and-critic` | One acts, one judges · advantage · one step, n steps, all: bias against noise (B1.3) · GAE by hand · several games at once: A2C, A3C | Colab | `pipeline`, `function-plot` | GAE with tests; actor-critic for CartPole | 9·07 |
| 3 | `pg-ppo` / `03-ppo` | Why too large a step destroys everything · the ratio of new and old · clipping, with a picture and four cases by hand · several rounds over the same data · KL as a warning light · the details that decide | Colab | `function-plot`, `loss` | PPO from scratch; the same solution as a well-known library | 9·08 |
| 4 | `pg-honest-rl` / `04-honest-experiments` | The same program, five random starts, five results · curves with ranges · bugs that only make it *a bit worse* · rewards that are outwitted: three real cases · what you write into a report | Colab | `distribution`, `comparator` | Find three bugs in a PPO that seems to work | **New** |
| 5 | `pg-project` / `05-project-landing` | **Project:** land a spacecraft (LunarLander) with your own PPO. Baseline by hand, several starts, a video, report | Colab | – | A mean return above a limit, over 100 episodes and 3 starts | New |

### F3. Reinforcement Learning for Language Models (`rl-for-language-models`)

**Src:** Christiano et al. 2017 · Ouyang et al. 2022 · Gao et al. 2023 (outwitting the judge) · Rafailov et al. 2023 (DPO) · Shao et al. 2024 (GRPO). **Test first** whether a small model (about 0.5 billion weights) can be trained on a free Colab GPU in reasonable time. If it can't, use your own GPT from E2.7 with tasks that suit it.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `rh-preferences` / `01-learning-from-preferences` | *A is better than B* · Bradley–Terry by hand, it's logistic regression (B2.5) · a reward model · who are the people who compare? disagreement · a model that rewards long answers | browser + Colab | `function-plot`, `comparator` | Bradley–Terry; a small reward model, and its blind spot | 9·09 |
| 2 | `rh-rlhf` / `02-rlhf` | Learn from examples, learn the judge, learn with the judge · PPO for texts: what's a state, what's an action? · don't drift away: KL (A5.11) · when the judge is outwitted · the curve: reward up, quality down | Colab | `pipeline`, `function-plot` | The whole chain with a tiny model and a reward that can be checked | 9·09 |
| 3 | `rh-dpo` / `03-dpo` | The same aim without a judge and without PPO · the derivation, step by step · one line of loss · β · what it can't do · which one when | browser + Colab | `computation-graph`, `comparator` | DPO loss with its gradient; against RLHF on the same data | 10·08 |
| 4 | `rh-grpo` / `04-grpo-and-checkable-answers` | Tasks whose answer a program can check · several answers, compared with each other: no critic · thinking longer · what goes wrong: shortcuts, one answer for everything · from AlphaZero to reasoning models: the same circle | Colab | `distribution`, `pipeline` | Group advantages by hand; GRPO on sums with a tiny model | 9·12 |
| 5 | `rh-project` / `05-project-teach-a-small-model` | **Project:** teach a small language model a task that can be checked. Before and after on new tasks, DPO or GRPO, look for shortcuts, report | Colab | – | Better on new tasks by more than chance | New |

### F4. Optional: Games, Groups and Robots (`rl-electives`)

**Src:** Silver et al. 2017, 2018 · Schrittwieser et al. 2020 · Lowe et al. 2017 · Tobin et al. 2017.

| # | Chapter | Subtopics | Runs | Lens | Apply | Site |
|---|---------|-----------|------|------|-------|------|
| 1 | `re-games` / `01-search-and-self-play` | A tree of moves · Monte Carlo tree search by hand · AlphaZero: network + search + playing against yourself · MuZero in short | browser + Colab | `tree-viewer` | Connect Four with MCTS | 9·12 |
| 2 | `re-multi-agent` / `02-several-learners` | The others learn, too · together, against each other, mixed · who earned it? · self-play and a league | browser + Colab | `grid`, `simulator` | Two learners in one grid world | 9·10 |
| 3 | `re-sim-to-real` / `03-from-simulation-to-the-real-world` | Simulations lie · vary everything at random · measure the real world · learn on with a few real data · being careful | Colab | `simulator`, `comparator` | A policy that survives a different world | 9·11 |

---

## After Part F (not split yet)

The order is decided, and the chapters aren't. Before one of these parts begins, split it as Part D was split: read every lesson of the phase, take out what VEXT already teaches, add what's missing, one project per module, and show the owner the split *before* writing.

| Part | From the site | What to keep in mind |
|---|---|---|
| LLMs from scratch | phase 10, and lessons 5·27 and 5·28 | Tokenizers (D1.6), a small GPT (E2.7), speculative decoding (E3.5), preferences, RLHF and DPO (F3) are then already done. Still open: data, distributed training, instruction tuning, evaluation, long contexts, quantisation, and walks through open models |
| LLM engineering | phase 11 | Constrained decoding (D5.3), embeddings (D4.5) and a first RAG (D4.8) are then already done. Go on from there |
| Tools and agents | phases 13 to 16 | |
| Running and safety | phases 17 and 18 | |
| Generative models, multimodal | phases 8 and 12 | |
| Computer vision | phase 4, and 7·09 | The old plan for CNNs: convolution · padding, stride, pooling · LeNet to ResNet · transfer learning · augmentation. `conv-stepper` is ready |
| Speech and audio | phase 6, and 7·10 | Builds on A7.6 (Fourier) |
| Electives | not on the site | Statistics and experiments for applied scientists: causal inference, uplift, CUPED, MCMC, regression diagnostics (about 12 chapters). In older notes, this was "Part E" |

---

## Setup before D1.1

One small patch without lesson content, title: `chore(curriculum): prepare the site for Parts D to F`.

1. **The website only knows the parts A to D.** Add `E` and `F` in `src/types/index.ts` (`part`), `src/content/validation.ts` (`z.enum`) and `src/lib/curriculum-parts.ts` (type, `CURRICULUM_PARTS`, `PART_ORDER`, the buckets in `groupModulesByPart`, and the regular expression `/^[A-D](\d+)$/`).
2. **Names and modules.** In `CURRICULUM_PARTS`: D becomes *Language*, E *Transformers*, F *Reinforcement Learning*. In `MODULE_PART_MAP`: remove `cnn-vision`, `sequences-rnns` and `transformers`, and add the modules of this file. Adapt `tests/curriculum-parts.test.ts` (it uses `cnn-vision` as D1).
3. **Order numbers** in `config.json`: D1 = 18, D2 = 19, D3 = 20, D4 = 21, D5 = 22, E1 to E3 = 23 to 25, F1 to F4 = 26 to 29. Each new `config.json` gets `"part"` and `"code"`. A module's folder is only made together with its first chapter.
4. **Old pointers** (done on 2 January 2027, all in one patch; the table stays here as a reference). Finished chapters used to point to the *old* Part D (D1 = images, D2 = sequences, D3 = transformers). Change the sentence in the JSON *and* in the script, but don't run the script again (see "Careful" at the top). One patch per chapter, or, if the owner agrees, one patch for all of them, because only numbers change. Find them with `grep -rnE "\bD[1-3](\.[0-9])?\b|Part [DE]\b" src/content/modules` (careful: in several programs, `D1` and `D2` are names of variables!).

| Old pointer is about | New pointer |
|---|---|
| images, convolution, CNN, freezing an image network, augmentation ("D1", "D1.5", "Part D") | *the later part on computer vision* (no number yet) |
| recurrent networks; LSTM, gates ("D2", "Part D") | D2.2; D2.4 |
| embeddings, word vectors, `nn.Embedding` ("D3", "Part D") | D1.4 |
| contrastive learning, embeddings for search ("Part D") | D4.5 |
| drawing the next word with a temperature ("Part D") | D2.7 |
| attention, the transformer, its block ("D3", "Part D") | E1.2, E1.5 |
| positions with sines and cosines ("Part D", "Part E") | E1.4 |
| shared weights for input and output ("D3") | E1.7 |
| LoRA, fine-tuning ("D3", "D1, D3") | E2.2 |
| the small GPT with pieces of words, longer windows ("D3") | E2.7 |
| Flash Attention ("D3") | E3.3 |
| reinforcement learning, exploration ("Part D") | F1.1 |
| reinforcement learning from feedback ("Part D") | F3.2 |
| models that create data, autoencoders ("Part D") | *the later part on generative models* |
| uplift modelling ("Part E", in C3.8) | *the electives* |

---

## Datasets for Parts D to F

**Candidates only.** The licences are noted from memory. Before using one: check the licence at the source, fix the version, look at the data yourself, and add it to the table in [`LEARNING_EXPERIENCE.md`](LEARNING_EXPERIENCE.md).

| For | Candidate |
|---|---|
| D1.2, D1.4 | Books from Project Gutenberg whose copyright has expired |
| D1.3, D1.8 | SMS Spam Collection (UCI) · 20 Newsgroups (scikit-learn; remove headers and quotes, otherwise it's a leak) · reviews with a clear licence |
| D1.6, D4.9 | Wikipedia in simple English and in Hindi (CC BY-SA) |
| D2.9, D2.10, E1.8 | Tatoeba sentence pairs (CC BY) |
| D3.1, D3.2 | Universal Dependencies, English and Hindi (the licence differs for each language) |
| D3.3, D3.4, D3.8 | WNUT 2017 (names in tweets) · Wikinews articles |
| D4.2 | SNLI, MultiNLI |
| D4.3 to D4.8, D4.10 | SciFact or another small collection from BEIR · SQuAD 2.0 (has questions without an answer) |
| D5.2, D5.4 | MultiWOZ |
| F1.6, F2 | The environments of Gymnasium |

**Ready-made models** (D4, D5, E2, F3): small, open, without a login, with a fixed version. They have to run on a free Colab computer.

---

## Visualizers (in order of first need)

All of these are built. Parts D to F are planned so that they work with what's there. Nice to have, but nothing waits for them: a *token splitter* (D1.6), a *beam tree* (D2.7), and a *grid world with arrows and values* (F1.2 to F1.5).

| Visualizer | First needed in | What it shows |
|------------|-----------------|---------------|
| `row-reduction` | A1.3 | Gaussian elimination step by step on a matrix |
| `unit-ball` | A2.1 | $\ell_1$ / $\ell_2$ / $\ell_\infty$ unit balls; reused in B2.4 |
| `eigen-explorer` | A3.2 | Drag a vector; see when $Av$ stays on the same line |
| `function-plot` | A4.1 | 1D function, tangent line, Taylor terms; reused in C1.3 |
| `gradient-field` | A4.4 | Arrows of the gradient over a contour plot |
| `computation-graph` | A4.7 | Nodes with forward values and backward gradients |
| `bayes-box` | A5.2 | Area diagram for prior × likelihood |
| `constraint-plot` | A6.4 | Contours plus a constraint curve and the tangent point |
| `threshold-slider` | B1.6 | Move the threshold and watch the confusion matrix and ROC point |
| `tree-viewer` | B3.5 | Decision tree with splits |
| `cluster-animator` | B5.1 | k-means / EM iterations |
| `nn-playground` | C1.2 | Small trainable network (TensorFlow-Playground style) |
| `conv-stepper` | D2.1 | Kernel sliding over an image grid |
| `unroll-viewer` | D2.2 | RNN unrolled across time |
| `attention-viewer` | D2.8 | Token-to-token attention heatmap |

Build a new one only when its first chapter is being written, and add its data shape to `docs/CONTENT_GUIDE.md`.

---

## How to produce each chapter (repeat for every chapter)

1. **Pick the next chapter** from this file, in order. Read its row, the chapters it builds on, and the matching lesson of the site (column *Site*).
2. **Measure first, then write.** Try out the experiments with real numbers. If the result is different from what you expected, the chapter tells the truth, and not the expectation.
3. **Write the generator** (for a new chapter) `scripts/content/<module>/<code>_<name>.py` with the helpers of `chapter_kit.py`. For Colab chapters, also use `notebook_kit.py`, which writes the page and `notebooks/<code>-<slug>.ipynb` together. Every number in the text is computed or checked with `assert`.
4. **What belongs in a chapter:** a short story · about 3,400 to 4,400 words in Understand (a project may have 5,000) · 9 to 10 worked examples with numbers · at least one thing to try out · a quick check · a pitfall · a part for the curious · Reinforce with a trace, a program, matching, cards and three open problems · Practice with 9 calculations, 5 programs and 3 questions of understanding · a test with 10 questions · Apply with 3 milestones. Simple English, short sentences.
5. **Register it:** the module's `config.json`, the tree in `scripts/content/README.md`, the tracker below, and a test file `tests/<prefix>-<slug>.test.ts` like that of the chapter before (it expects: the mistake in *Find the flaw* has index 2, the answer to question 3 is *False*, and there's a quick check in Understand).
6. **Check it:** `python3 scripts/content/verify_chapter.py <json>`, `npm run validate:content`, the tests, and the notebook from top to bottom, once empty as a learner finds it, and once with the solutions.
7. **Look at the page** with `UNLOCK_ALL=true`. Tables and quotes in Markdown are *not* shown in callouts: use the `comparison` block or a list.
8. **Commit** as `content(<module>): add <code> <title>`, one chapter per commit, and give the owner one patch (`git format-patch -1`). Don't push.

### Progress tracker

Update the status as chapters are finished: `todo` → `draft` → `reviewed` → `done`.

| Module | Chapters | Status |
|--------|----------|--------|
| A1 Linear Algebra | 8 | 8 draft (`01`–`08`: systems, matrices, Gaussian elimination, vector spaces, linear independence, basis and rank, linear mappings, affine spaces). Module content complete; old drafts removed. |
| A2 Analytic Geometry | 6 | 6 draft (`01-norms`, the reference chapter; `02-inner-products`; `03-lengths-distances-angles`; `04-orthogonality`; `05-orthogonal-projections`; `06-rotations`). Module content complete. |
| A3 Matrix Decompositions | 6 | 6 draft (`01-determinant-and-trace`, `02-eigenvalues-eigenvectors`, `03-lu-cholesky-qr`, `04-eigendecomposition-diagonalization`, `05-singular-value-decomposition`, `06-matrix-approximation`). Module content complete. |
| A4 Vector Calculus | 8 | 8 draft (`01-functions-and-derivatives`, `02-chain-rule-and-taylor`, `03-integrals`, `04-partial-derivatives-gradients`, `05-gradients-of-vector-functions`, `06-gradients-of-matrices`, `07-backpropagation-autodiff`, `08-hessian-multivariate-taylor`). Module content complete (expanded from 6: derivatives split, integrals added) |
| A5 Probability & Statistics | 11 | 11 draft (`01-probability-foundations`, `02-sum-product-bayes`, `03-discrete-distributions`, `04-continuous-distributions`, `05-expectation-and-variance`, `06-covariance-correlation-independence`, `07-gaussian-distribution`, `08-law-of-large-numbers-and-clt`, `09-estimation-and-confidence-intervals`, `10-hypothesis-testing-and-ab-tests`, `11-entropy-cross-entropy-kl`). Module content complete (expanded from 6: expectation, LLN/CLT, estimation, testing, information theory) |
| A6 Optimization | 5 | 5 draft (`01-gradient-descent`, `02-step-size-and-momentum`, `03-stochastic-gradient-descent`, `04-constrained-optimization-lagrange`, `05-convex-optimization`). Module content complete |
| A7 Math for AI | 8 | 8 draft (`01-tensors-and-einsum`, `02-numerical-stability`, `03-sampling-methods`, `04-statistical-tests`, `05-complex-numbers`, `06-fourier-transform`, `07-graphs`, `08-random-processes`). Module content complete |
| B1 ML Foundations | 7 | 7 draft (`01-what-is-machine-learning`, `02-train-validation-test`, `03-bias-variance-tradeoff`, `04-mle-and-map`, `05-regression-metrics`, `06-classification-metrics`, `07-cross-validation`). Module content complete |
| B2 Linear Models | 7 | 7 draft (`01-linear-regression`, `02-regression-with-gradient-descent`, `03-polynomial-features`, `04-ridge-lasso`, `05-logistic-regression`, `06-softmax-multiclass`, `07-bicycle-project`). Module content complete |
| B3 Classification | 7 | 7 draft (`01-k-nearest-neighbors`, `02-naive-bayes`, `03-svm-maximum-margin`, `04-soft-margin-and-kernels`, `05-decision-trees`, `06-generative-vs-discriminative-lda`, `07-fast-neighbour-search`). Module content complete |
| B4 Ensembles | 4 | 4 draft (`01-bagging-random-forests`, `02-adaboost-and-boosting`, `03-gradient-boosting`, `04-voting-and-stacking`). Module content complete |
| B5 Unsupervised | 6 | 6 draft (`01-k-means`, `02-gaussian-mixtures-em`, `03-principal-component-analysis`, `04-t-sne-and-umap`, `05-anomaly-detection`, `06-dbscan-and-hierarchical-clustering`). Module content complete |
| B6 Practical ML | 6 | 6 draft (`01-feature-engineering-scaling`, `02-missing-data`, `03-sklearn-pipelines`, `04-imbalanced-data`, `05-hyperparameter-tuning`, `06-end-to-end-project`), 0 todo |
| B7 Applied ML | 7 | 7 draft (`01-text-features`, `02-feature-selection`, `03-time-series`, `04-forecasting`, `05-ml-system-design`, `06-monitoring-and-drift`, `07-feature-stores-and-skew`). Module content complete |
| C1 Neural Networks | 8 | 8 draft (`01-perceptron`, `02-multilayer-perceptron`, `03-activation-functions`, `04-why-hidden-layers-work`, `05-loss-functions`, `06-backpropagation-by-hand`, `07-backpropagation-with-matrices`, `08-training-a-network`), 0 todo |
| C2 Training Deep Nets | 10 | 10 draft (`01-weight-initialization`, `02-momentum-and-rmsprop`, `03-adam-and-adamw`, `04-learning-rate-schedules`, `05-regularization`, `06-batch-normalization`, `07-layer-norm-and-rmsnorm`, `08-residual-connections`, `09-debugging-training`, `10-build-your-own-framework`). Module content complete |
| C3 PyTorch | 8 | 8 draft (`01-tensors-and-autograd`, `02-nn-module`, `03-datasets-and-dataloaders`, `04-the-training-loop`, `05-gpu-saving-loading`, `06-faster-training`, `07-jax`, `08-final-project`). Module content complete |
| D1 Text and Words | 8 | 8 draft (`01-cleaning-text`, `02-n-gram-language-models`, `03-sentiment-and-honest-labels`, `04-word2vec`, `05-glove-fasttext-and-bias`, `06-subword-tokenizers`, `07-topic-models`, `08-project-text-classifier`). Module content complete |
| D2 Networks That Read and Write | 10 | todo |
| D3 Structure in Sentences | 8 | todo |
| D4 Finding and Understanding | 10 | todo |
| D5 Conversation | 4 | todo |
| E1 Inside the Transformer | 8 | todo |
| E2 Three Families of Models | 7 | todo |
| E3 Fast and Large | 7 | todo |
| F1 Learning by Trial and Error | 7 | todo |
| F2 Policy Gradients | 5 | todo |
| F3 RL for Language Models | 5 | todo |
| F4 Optional: Games, Groups and Robots | 3 | todo |
