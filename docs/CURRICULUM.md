# VEXT Curriculum Roadmap

The full lesson map: **Part → Module → Chapter → Subtopics.**

- One **chapter** = one JSON file = one pass through the 5 stages (Understand → Reinforce → Practice → Test → Apply). Aim for **45–90 minutes** of learner time per chapter.
- One **module** = one folder in `src/content/modules/<module-id>/`, with a `config.json` listing its chapters in order.
- **Parts** group modules. They come from `plan.txt` and are called Parts (not Phases) so they don't clash with the build phases in `docs/PHASE_1_PLATFORM_READINESS.md`.

The ids and slugs below are the ones to use in `config.json`. Change them here first if you rename anything.

---

## Overview

| Part | Modules | Chapters | Main sources |
|------|---------|----------|--------------|
| **A. Math for ML** | A1–A7 | 52 | *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong), "MML" |
| **B. Classical ML** | B1–B7 | 44 | *ISLP* (theory), *Hands-On ML* (Géron, code), *PRML* (Bishop, deep maths) |
| **C. Deep Learning Foundations** | C1–C3 | 26 | *Deep Learning* (Goodfellow et al.), *Deep Learning with PyTorch* / fast.ai |
| **D. Advanced Architectures** | D1–D3 | 16 | Later chapters of Géron and Goodfellow, key papers |
| **Total** | **20 modules** | **138 chapters** | |

**Suggested first release (MVP):** Part A, modules A1–A4 (28 chapters). Ship and test those with real learners before writing Part B.

### How the parts depend on each other

```
A1 Linear Algebra ──► A2 Analytic Geometry ──► A3 Matrix Decompositions ─┐
                                                                          ├──► B5 Unsupervised (PCA)
A4 Vector Calculus ──► A6 Optimization ──► B2 Linear Models ──► C1 Neural Nets ──► C2 Training ──► D1 CNNs
A5 Probability ──────► B1 ML Foundations (MLE/MAP) ──► B3, B4, B5            └──► D2 Sequences ──► D3 Transformers
```

A5 uses integrals from A4.3 (densities, expected values), so finish at least A4.1–A4.3 before A5.4.

Inside a module, chapters unlock in order (build task T10). Across modules, the arrows show what a learner should finish first. The app doesn't enforce this between modules yet.

### Legend for the tables

- **Lens:** a visualizer from `VisualizerRegistry`: `geometry`, `grid`, `graph`, `pipeline`, `comparator`, `boundary`, `loss`, `distribution`, `probability`, `simulator`, `playground`, `sandbox`, `interpreter`. **NEW:** marks a visualizer that has to be built before that chapter.
- **Apply:** the small project for the Apply stage, graded with Python `tests` in Pyodide.
- **Src:** book section to extract from.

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

## Part D: Advanced Architectures

*Goal: specialized intelligence for images, sequences and language.* Same code note as Part C.

### D1. Convolutional Networks (`cnns`)

**Src:** Goodfellow Ch. 9 · Géron Ch. 14.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `cnn-convolution` / `01-the-convolution-operation` | Kernels/filters · sliding window · edge detection · feature maps | `grid`, NEW: `conv-stepper` | `conv2d` in NumPy |
| 2 | `cnn-layers` / `02-padding-stride-pooling` | Padding · stride · output-size formula · max/avg pooling | `grid` | Output-shape calculator plus pooling |
| 3 | `cnn-architectures` / `03-cnn-architectures` | LeNet → AlexNet → VGG → ResNet · skip connections | `graph`, pipeline | Count parameters of a small CNN |
| 4 | `cnn-transfer` / `04-transfer-learning` | Pretrained features · fine-tuning vs feature extraction | pipeline | Fine-tune plan for a small dataset |
| 5 | `cnn-augmentation` / `05-data-augmentation` | Flips, crops, color jitter · why it regularizes | `comparator` | Augmentation functions in NumPy |

### D2. Sequence Models (`sequence-models`)

**Src:** Goodfellow Ch. 10 · Géron Ch. 15–16.

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `seq-rnn` / `01-recurrent-neural-networks` | Sequences & state · RNN cell · unrolling | `pipeline`, NEW: `unroll-viewer` | RNN forward pass in NumPy |
| 2 | `seq-bptt` / `02-bptt-and-vanishing-gradients` | Backprop through time · vanishing/exploding gradients · gradient clipping | `loss`, `distribution` | Show gradient shrinkage over time steps |
| 3 | `seq-lstm-gru` / `03-lstm-and-gru` | Gates · cell state · GRU simplification | `pipeline` | LSTM cell forward pass |
| 4 | `seq-seq2seq` / `04-sequence-to-sequence` | Encoder–decoder · teacher forcing · the bottleneck problem (motivates attention) | `pipeline` | Toy reverse-a-sequence model design |

### D3. Attention & Transformers (`transformers`)

**Src:** Géron Ch. 16 · "Attention Is All You Need" (Vaswani et al., 2017) · *The Illustrated Transformer* (as a reference only).

| # | Chapter | Subtopics | Lens | Apply |
|---|---------|-----------|------|-------|
| 1 | `tf-embeddings` / `01-tokens-and-embeddings` | Tokenization · one-hot vs embeddings · semantic similarity | geometry | Cosine-similarity word search |
| 2 | `tf-attention` / `02-attention-mechanism` | Queries, keys, values · scaled dot-product · attention weights as soft lookup | `grid` (attention heatmap), NEW: `attention-viewer` | Scaled dot-product attention in NumPy |
| 3 | `tf-self-attention` / `03-self-and-multi-head-attention` | Self-attention · multi-head · masking | `attention-viewer` | Multi-head attention with masking |
| 4 | `tf-transformer-block` / `04-the-transformer-block` | Positional encoding · residuals + layer norm · feed-forward · full block | pipeline | Transformer block forward pass |
| 5 | `tf-bert-gpt` / `05-encoders-decoders-bert-gpt` | Encoder-only vs decoder-only · BERT (masked LM) vs GPT (next token) | comparator | Causal mask vs bidirectional mask |
| 6 | `tf-pretraining` / `06-pretraining-and-fine-tuning` | Pretraining objectives · fine-tuning · scaling (brief) · where LLMs go next | pipeline | Design a fine-tuning plan for a task |
| 7 | `tf-capstone` / `07-mini-gpt-project` | Character-level tiny transformer, end to end | pipeline | Train on a tiny text; sample output |

---

## New visualizers to build (in order of first need)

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
| `conv-stepper` | D1.1 | Kernel sliding over an image grid |
| `unroll-viewer` | D2.1 | RNN unrolled across time |
| `attention-viewer` | D3.2 | Token-to-token attention heatmap |

Build each one only when its first chapter is being written, and add its data shape to `docs/CONTENT_GUIDE.md`.

---

## How to produce each chapter (repeat for every chapter)

1. **Pick the next chapter** from this file, in order.
2. **Extract** the listed book section (the `plan.txt` workflow: send the table of contents, filter the topics, send the text).
3. **Check components:** every block and visualizer the chapter needs must be ✅ in `docs/COMPONENTS.md`. If one isn't, use the closest ✅ one and mark the block with `"_upgrade"`.
4. **Generate** the chapter JSON with the prompt in `docs/CONTENT_GUIDE.md`. Give it this chapter's **id, slug, subtopics, lens and Apply idea** from the table above.
5. **Run `npm run validate:content`** and fix what it reports.
6. **Review it yourself** with `UNLOCK_ALL=true`: read everything, then solve it as a learner. AI-written answers and tests are often slightly wrong, and the validator can't check the maths.
7. **Commit** as `content(A1.5): linear independence`, and mark it done in the tracker below.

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
| A7 Math for AI | 8 | 7 draft (`01-tensors-and-einsum`, `02-numerical-stability`, `03-sampling-methods`, `04-statistical-tests`, `05-complex-numbers`, `06-fourier-transform`, `07-graphs`), 1 todo |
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
| D1 CNNs | 5 | todo |
| D2 Sequence Models | 4 | todo |
| D3 Transformers | 7 | todo |
