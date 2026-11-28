"""The pairwise regression of the fusion model: it learns the order of the ratings.

Ratings of affect are more reliable as an order than as values or classes (Yannakakis, Cowie and Busso
2017, ACII; Martinez, Yannakakis and Hallam 2014, IEEE Trans. Affective Computing). For every pair of
rated trials of one training participant with different ratings, the trial rated higher must get the
higher score (logistic regression without intercept on the difference of their standardised inputs, each
pair once in each direction). Its strength is C = n_trials / n_pairs, so that the pairs weigh in total
what the trials weigh in a two-class regression (C = 1). The answer is "high" when the score is above
zero: the inputs are already centred within the participant. Used by model/train_fusion.py.
"""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def pairs(rating: np.ndarray, who: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows (higher, lower) of every pair of `rows` of one participant whose ratings differ."""
    hi, lo = [], []
    order = np.argsort(who[rows], kind="stable")
    rows = rows[order]
    bounds = np.flatnonzero(np.r_[True, who[rows][1:] != who[rows][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = rows[a:b]
        i, j = np.nonzero(rating[r][:, None] > rating[r][None, :])
        hi.append(r[i]), lo.append(r[j])
    return np.concatenate(hi), np.concatenate(lo)


def rank_fit(x: np.ndarray, rating: np.ndarray, who: np.ndarray, train: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and scale of the inputs of the training rows, and the coefficients of the pairwise regression.

    The coefficients are zero (every score 0.5) without a pair or without any variation of the inputs.
    """
    scaler = StandardScaler().fit(x[train])
    hi, lo = pairs(rating, who, train)
    if len(hi) == 0 or np.ptp(x[train], axis=0).max() == 0:
        return scaler.mean_, scaler.scale_, np.zeros(x.shape[1])
    z = scaler.transform(x)
    d = z[hi] - z[lo]
    model = LogisticRegression(C=len(train) / len(hi), fit_intercept=False, max_iter=1000)
    model.fit(np.vstack([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])
    return scaler.mean_, scaler.scale_, model.coef_[0]


def rank_scores(x: np.ndarray, rating: np.ndarray, who: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Probability-like score (above 0.5: rated high) of the test rows from the pairwise regression."""
    mean, scale, coef = rank_fit(x, rating, who, train)
    return expit((x[test] - mean) / scale @ coef)
