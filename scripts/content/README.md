# Content scripts

Every real chapter is **generated** by a Python script, so every number in the lesson is computed or asserted in code instead of typed by hand.

```
scripts/content/
  prose.py                           # polish the English of a finished chapter without opening its JSON (list, export, apply)
                                     # also finds hints that spoil the solution, and answers that stand out by their length
  verify_chapter.py                  # correctness checks for any chapter (run it on every chapter)
  deepen/                            # adds depth to finished chapters; run these after the generators
  chapter_kit.py                     # shared helpers for the generators, used from B7 on
  notebook_kit.py                    # for chapters that run in Colab: writes the page and notebooks/*.ipynb together (needs torch for C3, and only pandas and scikit-learn for B2.7)
  pytorch-practice/
    c3_1_tensors.py                  # generates chapters/01-tensors-and-autograd.json
    c3_2_modules.py                  # generates chapters/02-nn-module.json
    c3_3_data.py                     # generates chapters/03-datasets-and-dataloaders.json
    c3_4_loop.py                     # generates chapters/04-the-training-loop.json
    c3_5_gpu.py                      # generates chapters/05-gpu-saving-loading.json
    c3_6_faster.py                   # generates chapters/06-faster-training.json
    c3_7_jax.py                      # generates chapters/07-jax.json
    c3_8_project.py                  # generates chapters/08-final-project.json
    solutions/
      01-tensors-and-autograd.apply.py
      02-nn-module.apply.py
      03-datasets-and-dataloaders.apply.py
      04-the-training-loop.apply.py
      05-gpu-saving-loading.apply.py
      06-faster-training.apply.py
      07-jax.apply.py
      08-final-project.apply.py
  text-and-words/
    lab.py                           # the measured tables of D1 (downloads open datasets in a fixed version, needs nltk)
    d1_1_cleaning.py                 # generates chapters/01-cleaning-text.json
    d1_2_ngrams.py                   # generates chapters/02-n-gram-language-models.json
    d1_3_sentiment.py                # generates chapters/03-sentiment-and-honest-labels.json
    d1_4_word2vec.py                 # generates chapters/04-word2vec.json (needs gensim and scipy)
    d1_5_glove.py                    # generates chapters/05-glove-fasttext-and-bias.json and its notebook (needs gensim and scikit-learn)
    d1_6_subword.py                  # generates chapters/06-subword-tokenizers.json and its notebook (needs tiktoken and sentencepiece)
    d1_7_topics.py                   # generates chapters/07-topic-models.json and its notebook (takes about two minutes)
    d1_8_project.py                  # generates chapters/08-project-text-classifier.json and its notebook (the D1 project, in Colab)
    solutions/
      01-cleaning-text.apply.py
      02-n-gram-language-models.apply.py
      03-sentiment-and-honest-labels.apply.py
      04-word2vec.apply.py
      05-glove-fasttext-and-bias.apply.py
      06-subword-tokenizers.apply.py
      07-topic-models.apply.py
      08-project-text-classifier.apply.py
  training-deep-nets/
    lab.py                           # torch experiments behind the measured tables of C2
    c2_1_initialization.py           # generates chapters/01-weight-initialization.json
    c2_2_rmsprop.py                  # generates chapters/02-momentum-and-rmsprop.json
    c2_3_adam.py                     # generates chapters/03-adam-and-adamw.json
    c2_4_schedules.py                # generates chapters/04-learning-rate-schedules.json
    c2_5_regularization.py           # generates chapters/05-regularization.json
    c2_6_batchnorm.py                # generates chapters/06-batch-normalization.json
    c2_7_layernorm.py                # generates chapters/07-layer-norm-and-rmsnorm.json
    c2_8_residual.py                 # generates chapters/08-residual-connections.json
    c2_9_debugging.py                # generates chapters/09-debugging-training.json
    c2_10_framework.py               # generates chapters/10-build-your-own-framework.json
    solutions/
      01-weight-initialization.apply.py
      02-momentum-and-rmsprop.apply.py
      03-adam-and-adamw.apply.py
      04-learning-rate-schedules.apply.py
      05-regularization.apply.py
      06-batch-normalization.apply.py
      07-layer-norm-and-rmsnorm.apply.py
      08-residual-connections.apply.py
      09-debugging-training.apply.py
      10-build-your-own-framework.apply.py
  math-for-ai/
    a7_1_tensors.py                  # generates chapters/01-tensors-and-einsum.json
    a7_2_numerics.py                 # generates chapters/02-numerical-stability.json
    a7_3_sampling.py                 # generates chapters/03-sampling-methods.json
    a7_4_stats_tests.py              # generates chapters/04-statistical-tests.json
    a7_5_complex.py                  # generates chapters/05-complex-numbers.json
    a7_6_fourier.py                  # generates chapters/06-fourier-transform.json
    a7_7_graphs.py                   # generates chapters/07-graphs.json
    a7_8_processes.py                # generates chapters/08-random-processes.json
    solutions/
      01-tensors-and-einsum.apply.py
      02-numerical-stability.apply.py
      03-sampling-methods.apply.py
      04-statistical-tests.apply.py
      05-complex-numbers.apply.py
      06-fourier-transform.apply.py
      07-graphs.apply.py
      08-random-processes.apply.py
  classification/
    b3_1_knn.py                      # generates chapters/01-k-nearest-neighbors.json
    b3_2_naive_bayes.py              # generates chapters/02-naive-bayes.json
    b3_3_svm_margin.py               # generates chapters/03-svm-maximum-margin.json
    b3_4_soft_kernels.py             # generates chapters/04-soft-margin-and-kernels.json
    b3_5_trees.py                    # generates chapters/05-decision-trees.json
    b3_6_lda.py                      # generates chapters/06-generative-vs-discriminative-lda.json (needs scikit-learn)
    b3_7_neighbours.py               # generates chapters/07-fast-neighbour-search.json
    solutions/
      01-k-nearest-neighbors.apply.py
      02-naive-bayes.apply.py
      03-svm-maximum-margin.apply.py
      04-soft-margin-and-kernels.apply.py
      05-decision-trees.apply.py
      06-generative-vs-discriminative-lda.apply.py
      07-fast-neighbour-search.apply.py
  ensembles/
    b4_1_forests.py                  # generates chapters/01-bagging-random-forests.json
    b4_2_adaboost.py                 # generates chapters/02-adaboost-and-boosting.json
    b4_3_gradient_boosting.py        # generates chapters/03-gradient-boosting.json
    b4_4_stacking.py                 # generates chapters/04-voting-and-stacking.json
    solutions/
      01-bagging-random-forests.apply.py
      02-adaboost-and-boosting.apply.py
      03-gradient-boosting.apply.py
      04-voting-and-stacking.apply.py
  unsupervised/
    b5_1_kmeans.py                   # generates chapters/01-k-means.json
    b5_2_gmm.py                      # generates chapters/02-gaussian-mixtures-em.json
    b5_3_pca.py                      # generates chapters/03-principal-component-analysis.json
    b5_4_tsne.py                     # generates chapters/04-t-sne-and-umap.json (uses the digits of b5_3_pca.py)
    b5_5_anomaly.py                  # generates chapters/05-anomaly-detection.json
    b5_6_dbscan.py                   # generates chapters/06-dbscan-and-hierarchical-clustering.json (needs scikit-learn and scipy)
    solutions/
      01-k-means.apply.py
      02-gaussian-mixtures-em.apply.py
      03-principal-component-analysis.apply.py
      04-t-sne-and-umap.apply.py
      05-anomaly-detection.apply.py
      06-dbscan-and-hierarchical-clustering.apply.py
  neural-networks/
    c1_1_perceptron.py               # generates chapters/01-perceptron.json
    c1_2_mlp.py                      # generates chapters/02-multilayer-perceptron.json
    c1_3_activations.py              # generates chapters/03-activation-functions.json
    c1_4_why_hidden_layers.py        # generates chapters/04-why-hidden-layers-work.json
    c1_5_loss_functions.py           # generates chapters/05-loss-functions.json
    c1_6_backprop_by_hand.py         # generates chapters/06-backpropagation-by-hand.json
    c1_7_backprop_matrices.py        # generates chapters/07-backpropagation-with-matrices.json
    c1_8_training.py                 # generates chapters/08-training-a-network.json
    solutions/
      01-perceptron.apply.py
      02-multilayer-perceptron.apply.py
      03-activation-functions.apply.py
      04-why-hidden-layers-work.apply.py
      05-loss-functions.apply.py
      06-backpropagation-by-hand.apply.py
      07-backpropagation-with-matrices.apply.py
      08-training-a-network.apply.py
  practical-ml/
    b6_1_features.py                 # generates chapters/01-feature-engineering-scaling.json
    b6_2_missing.py                  # generates chapters/02-missing-data.json
    b6_3_pipelines.py                # generates chapters/03-sklearn-pipelines.json (needs scikit-learn and pandas)
    b6_4_imbalanced.py               # generates chapters/04-imbalanced-data.json (needs scikit-learn)
    b6_5_tuning.py                   # generates chapters/05-hyperparameter-tuning.json (needs scikit-learn)
    b6_6_project.py                  # generates chapters/06-end-to-end-project.json (needs scikit-learn and pandas)
    solutions/
      01-feature-engineering-scaling.apply.py
      02-missing-data.apply.py
      03-sklearn-pipelines.apply.py
      04-imbalanced-data.apply.py
      05-hyperparameter-tuning.apply.py
      06-end-to-end-project.apply.py
  applied-ml/
    b7_1_text.py                     # generates chapters/01-text-features.json
    b7_2_selection.py                # generates chapters/02-feature-selection.json
    b7_3_time_series.py              # generates chapters/03-time-series.json
    b7_4_forecasting.py              # generates chapters/04-forecasting.json
    b7_5_system_design.py            # generates chapters/05-ml-system-design.json
    b7_6_monitoring.py               # generates chapters/06-monitoring-and-drift.json
    b7_7_feature_store.py            # generates chapters/07-feature-stores-and-skew.json
    solutions/
      01-text-features.apply.py
      02-feature-selection.apply.py
      03-time-series.apply.py
      04-forecasting.apply.py
      05-ml-system-design.apply.py
      06-monitoring-and-drift.apply.py
      07-feature-stores-and-skew.apply.py
  linear-algebra/
    a1_1_systems.py                  # generates chapters/01-systems-of-equations.json
    a1_2_matrices.py                 # generates chapters/02-matrices.json
    a1_3_gaussian.py                 # generates chapters/03-gaussian-elimination.json
    a1_4_vector_spaces.py            # generates chapters/04-vector-spaces.json (no Apply stage)
    a1_5_independence.py             # generates chapters/05-linear-independence.json
    a1_6_basis_rank.py               # generates chapters/06-basis-and-rank.json
    a1_7_linear_mappings.py          # generates chapters/07-linear-mappings.json
    a1_8_affine_spaces.py            # generates chapters/08-affine-spaces.json
    solutions/
      01-systems-of-equations.apply.py   # Apply reference solutions (never shipped to learners)
      02-matrices.apply.py
      03-gaussian-elimination.apply.py
      05-linear-independence.apply.py
      06-basis-and-rank.apply.py
      07-linear-mappings.apply.py
      08-affine-spaces.apply.py
  analytic-geometry/
    a2_2_inner_products.py           # generates chapters/02-inner-products.json
    a2_3_lengths_angles.py           # generates chapters/03-lengths-distances-angles.json
    a2_4_orthogonality.py            # generates chapters/04-orthogonality.json
    a2_5_projections.py              # generates chapters/05-orthogonal-projections.json
    a2_6_rotations.py                # generates chapters/06-rotations.json
    solutions/
      02-inner-products.apply.py
      03-lengths-distances-angles.apply.py
      04-orthogonality.apply.py
      05-orthogonal-projections.apply.py
      06-rotations.apply.py
  matrix-decompositions/
    a3_1_determinant_trace.py        # generates chapters/01-determinant-and-trace.json
    a3_2_eigen.py                    # generates chapters/02-eigenvalues-eigenvectors.json
    a3_3_lu_cholesky_qr.py           # generates chapters/03-lu-cholesky-qr.json
    a3_4_eigendecomposition.py       # generates chapters/04-eigendecomposition-diagonalization.json
    a3_5_svd.py                      # generates chapters/05-singular-value-decomposition.json
    a3_6_matrix_approximation.py     # generates chapters/06-matrix-approximation.json
    solutions/
      01-determinant-and-trace.apply.py
      02-eigenvalues-eigenvectors.apply.py
      03-lu-cholesky-qr.apply.py
      04-eigendecomposition-diagonalization.apply.py
      05-singular-value-decomposition.apply.py
      06-matrix-approximation.apply.py
  linear-models/
    b2_1_linear_regression.py        # generates chapters/01-linear-regression.json
    b2_2_regression_gd.py            # generates chapters/02-regression-with-gradient-descent.json
    b2_3_polynomial_features.py      # generates chapters/03-polynomial-features.json
    b2_4_ridge_lasso.py              # generates chapters/04-ridge-lasso.json
    b2_5_logistic_regression.py      # generates chapters/05-logistic-regression.json
    b2_6_softmax.py                  # generates chapters/06-softmax-multiclass.json
    b2_7_project.py                  # generates chapters/07-bicycle-project.json
    solutions/
      01-linear-regression.apply.py
      02-regression-with-gradient-descent.apply.py
      03-polynomial-features.apply.py
      04-ridge-lasso.apply.py
      05-logistic-regression.apply.py
      06-softmax-multiclass.apply.py
      07-bicycle-project.apply.py
  ml-foundations/
    b1_1_what_is_ml.py               # generates chapters/01-what-is-machine-learning.json
    b1_2_data_splits.py              # generates chapters/02-train-validation-test.json
    b1_3_bias_variance.py            # generates chapters/03-bias-variance-tradeoff.json
    b1_4_mle_map.py                  # generates chapters/04-mle-and-map.json
    b1_5_regression_metrics.py       # generates chapters/05-regression-metrics.json
    b1_6_classification_metrics.py   # generates chapters/06-classification-metrics.json
    b1_7_cross_validation.py         # generates chapters/07-cross-validation.json
    solutions/
      01-what-is-machine-learning.apply.py
      02-train-validation-test.apply.py
      03-bias-variance-tradeoff.apply.py
      04-mle-and-map.apply.py
      05-regression-metrics.apply.py
      06-classification-metrics.apply.py
      07-cross-validation.apply.py
  optimization/
    a6_1_gradient_descent.py         # generates chapters/01-gradient-descent.json
    a6_2_step_size_momentum.py       # generates chapters/02-step-size-and-momentum.json
    a6_3_stochastic_gradient_descent.py  # generates chapters/03-stochastic-gradient-descent.json
    a6_4_constrained_lagrange.py     # generates chapters/04-constrained-optimization-lagrange.json
    a6_5_convex_optimization.py      # generates chapters/05-convex-optimization.json
    solutions/
      01-gradient-descent.apply.py
      02-step-size-and-momentum.apply.py
      03-stochastic-gradient-descent.apply.py
      04-constrained-optimization-lagrange.apply.py
      05-convex-optimization.apply.py
  probability/
    a5_1_probability_foundations.py  # generates chapters/01-probability-foundations.json
    a5_2_sum_product_bayes.py        # generates chapters/02-sum-product-bayes.json
    a5_3_discrete_distributions.py   # generates chapters/03-discrete-distributions.json
    a5_4_continuous_distributions.py # generates chapters/04-continuous-distributions.json
    a5_5_expectation_variance.py     # generates chapters/05-expectation-and-variance.json
    a5_6_covariance_correlation.py   # generates chapters/06-covariance-correlation-independence.json
    a5_7_gaussian.py                 # generates chapters/07-gaussian-distribution.json
    a5_8_limit_theorems.py           # generates chapters/08-law-of-large-numbers-and-clt.json
    a5_9_estimation.py               # generates chapters/09-estimation-and-confidence-intervals.json
    a5_10_hypothesis_testing.py      # generates chapters/10-hypothesis-testing-and-ab-tests.json
    a5_11_information_theory.py      # generates chapters/11-entropy-cross-entropy-kl.json
    solutions/
      01-probability-foundations.apply.py
      02-sum-product-bayes.apply.py
      03-discrete-distributions.apply.py
      04-continuous-distributions.apply.py
      05-expectation-and-variance.apply.py
      06-covariance-correlation-independence.apply.py
      07-gaussian-distribution.apply.py
      08-law-of-large-numbers-and-clt.apply.py
      09-estimation-and-confidence-intervals.apply.py
      10-hypothesis-testing-and-ab-tests.apply.py
      11-entropy-cross-entropy-kl.apply.py
  vector-calculus/
    a4_1_functions_derivatives.py    # generates chapters/01-functions-and-derivatives.json
    a4_2_chain_rule_taylor.py        # generates chapters/02-chain-rule-and-taylor.json
    a4_3_integrals.py                # generates chapters/03-integrals.json
    a4_4_partials_gradients.py       # generates chapters/04-partial-derivatives-gradients.json
    a4_5_jacobians.py                # generates chapters/05-gradients-of-vector-functions.json
    a4_6_matrix_gradients.py         # generates chapters/06-gradients-of-matrices.json
    a4_7_backprop_autodiff.py        # generates chapters/07-backpropagation-autodiff.json
    a4_8_hessian_taylor.py           # generates chapters/08-hessian-multivariate-taylor.json
    solutions/
      01-functions-and-derivatives.apply.py
      02-chain-rule-and-taylor.apply.py
      03-integrals.apply.py
      04-partial-derivatives-gradients.apply.py
      05-gradients-of-vector-functions.apply.py
      06-gradients-of-matrices.apply.py
      07-backpropagation-autodiff.apply.py
      08-hessian-multivariate-taylor.apply.py
```

## Changing a chapter

1. Edit the generator script, not the JSON (the JSON is overwritten on every run).
2. Regenerate: `python3 scripts/content/linear-algebra/a1_1_systems.py`
3. Check correctness: `python3 scripts/content/verify_chapter.py src/content/modules/linear-algebra/chapters/01-systems-of-equations.json`
   - every coding solution passes its tests and every starter fails them;
   - the Apply reference solution passes every milestone;
   - every `runnable-code` block prints its `expectedOutput`;
   - answer indices, orders and code-trace predictions are consistent.
4. Check the schema: `npm run validate:content`
5. Run the chapter's tests: `npx vitest run tests/la-01-systems.test.ts`

Requires Python 3 with `numpy`, `scikit-learn` and `pandas` (`pip install numpy scikit-learn pandas`; the last two only for some chapters).

## Answers that may vary a little

- **A tolerance:** `"tolerance": 0.01` next to the answer, as before.
- **A range:** write the expected answer as `"0.85..0.95"`. Everything from 0.85 to 0.95 is right. This works in every numeric
  question: quiz, practice, quick checks, fill-in steps and traces.
- **No tolerance given:** an answer written with two or more decimals (`"0.33"`) accepts everything that rounds to it (`0.333`).
- **What learners may type:** `1,200`, `1e-5`, `2/3`, and `97%` (counts as 97 and as 0.97).
- **Apply in the editor:** the tests are Python, so write `assert 0.9 <= accuracy <= 1`.
- **Outputs pasted from a notebook:** see `output_test` in `notebook_kit.py` (`allow={0: (0.9, 1.0)}`).
