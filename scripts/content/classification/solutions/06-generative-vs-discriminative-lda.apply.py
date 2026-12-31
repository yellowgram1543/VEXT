# Reference solution for the B3.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def fit_lda(X, y):
    classes = np.unique(y)
    priors = np.array([np.mean(y == c) for c in classes])
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    # one shared covariance: the spread of every point around the mean of its OWN class
    R = X - means[np.searchsorted(classes, y)]
    cov = R.T @ R / (len(X) - len(classes))
    return {"classes": classes, "priors": priors, "means": means, "cov_inv": np.linalg.inv(cov)}


def predict_lda(model, X):
    M, P = model["means"], model["cov_inv"]
    scores = X @ P @ M.T - 0.5 * np.sum(M @ P * M, axis=1) + np.log(model["priors"])
    return model["classes"][scores.argmax(axis=1)]


def fit_predict_qda(X_train, y_train, X_test):
    classes, scores = np.unique(y_train), []
    for c in classes:
        A = X_train[y_train == c]
        cov, D = np.cov(A, rowvar=False), X_test - A.mean(axis=0)
        distance = np.sum(D @ np.linalg.inv(cov) * D, axis=1)
        scores.append(np.log(len(A) / len(X_train)) - 0.5 * np.linalg.slogdet(cov)[1] - 0.5 * distance)
    return classes[np.argmax(scores, axis=0)]
