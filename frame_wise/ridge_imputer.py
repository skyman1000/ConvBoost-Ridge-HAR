from operator import index
from pathlib import Path

import numpy as np


RIDGE_PENALTY = 0.01


class RidgeImputer:
    """Reconstruct known missing channels from standardized observations."""

    def __init__(self, mean, covariance, penalty=RIDGE_PENALTY):
        self.mean = mean
        self.covariance = covariance
        self.penalty = penalty
        self._cache = {}

    @classmethod
    def fit(cls, train_x):
        return cls(train_x.mean(axis=0, dtype=np.float64), np.cov(train_x, rowvar=False, bias=True))

    def save(self, path):
        path = Path(path)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as output:
            np.savez(output, mean=self.mean, covariance=self.covariance, penalty=self.penalty)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['mean'], data['covariance'], data['penalty'].item())

    def coefficients(self, missing_channels):
        missing = tuple(sorted(index(channel) for channel in missing_channels))
        n_channels = len(self.mean)
        if not missing or len(set(missing)) != len(missing) or missing[0] < 0 or missing[-1] >= n_channels:
            raise ValueError('Missing channels must be distinct, valid channel indices')
        if len(missing) == n_channels:
            raise ValueError('At least one observed channel is required')
        if missing not in self._cache:
            observed = np.setdiff1d(np.arange(n_channels), missing)
            weights = np.linalg.solve(
                self.covariance[np.ix_(observed, observed)] + self.penalty * np.eye(len(observed)),
                self.covariance[np.ix_(observed, missing)],
            )
            bias = self.mean[list(missing)] - self.mean[observed] @ weights
            self._cache[missing] = observed, weights, bias
        return self._cache[missing]
