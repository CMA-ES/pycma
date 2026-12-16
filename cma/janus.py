"""JANUS infill for continuous nonlinear least squares.

Fitting an exponential decay illustrates the interface. Each model evaluation
returns a vector of signed errors in the same order as the observations.
The strategy receives the sum of their squares.

>>> import cma, numpy as np
>>> from cma.janus import JANUS, _fit
>>> t = np.linspace(0., 2., 9)
>>> observations = 2.0 * np.exp(-0.8 * t)
>>> es = cma.CMAEvolutionStrategy([1., 1.5], 0.4,
...         dict(bounds=[0, 4], verbose=-9, seed=42, popsize=6))
>>> search = JANUS(es)
>>> for _ in range(40):
...     X = search.ask()
...     assert len(X) == es.popsize and np.all((np.array(X) >= 0) & (np.array(X) <= 4))
...     search.tell(X, [a * np.exp(-b * t) - observations for a, b in X])
>>> assert es.countevals == 40 * es.popsize
>>> assert np.allclose(es.result.xbest, [2., 0.8], atol=0.02)

The fit favors exploration along the less sensitive coordinate. Constant
residuals give no information, leaving all slots to the strategy.

>>> X = np.array([[1., 0], [-1., 0], [0, 1.], [0, -1.]])
>>> step, factor = _fit(X, X * [4, 1] - [3, 0], 1.)
>>> covariance = np.dot(factor, factor.T)
>>> assert np.allclose(step, [1 - 3.2 / (3.2**2 + 1), 0])
>>> assert covariance[0, 0] < covariance[1, 1] and np.isclose(np.trace(covariance), 1)
>>> assert _fit(X, np.ones_like(X), 1.) == (None, None)

Existing injections take precedence. A rejected batch can be corrected
without drawing or evaluating the population again.

>>> es = cma.CMAEvolutionStrategy([0., 0.], 0.5,
...         dict(seed=17, popsize=6, verbose=-9, CMA_mirrors=0))
>>> search = JANUS(es, window=6, interval=1, fraction=1)
>>> X = search.ask()
>>> search.tell(X, [[np.nan]] * 6)
Traceback (most recent call last):
    ...
ValueError: sum of squared residuals must be finite
>>> assert es.countiter == 0
>>> search.tell(X, [x - 0.1 for x in X])
>>> es.inject([[0.1, 0.2]], force=True)
>>> X = search.ask()
>>> assert np.allclose(X[0], [0.1, 0.2]) and len(X) == 6
>>> assert es.number_of_injections_delivered == 5
>>> search.tell(X, [[1.0]] * 6)
Traceback (most recent call last):
    ...
ValueError: expected nonempty residual vectors of constant length
>>> search.tell(X, [x - 0.1 for x in X])
>>> assert es.countevals == 12

Fit in the strategy's internal coordinates, even when the returned points
contain fixed variables.

>>> es = cma.CMAEvolutionStrategy([0.5] * 3, 0.3, dict(
...     seed=24, verbose=-9, bounds=[0, 1], fixed_variables={1: 0.25}))
>>> search = JANUS(es, window=es.popsize, interval=1)
>>> for _ in range(4):
...     X = search.ask()
...     assert all(x[1] == 0.25 for x in X)
...     search.tell(X, [x - 0.4 for x in X])
>>> assert es.countevals == 4 * es.popsize

Reference: Yu et al., JANUS: Online Jacobian-Aligned Infill for Black-Box
Optimization, https://arxiv.org/abs/2608.22862.
"""
from __future__ import division
from collections import deque

import numpy as np


def _fit(points, residuals, damping):
    """Return a Gauss-Newton proposal and a unit-trace exploration factor."""
    if np.all(residuals == residuals[0]):
        return None, None
    # Standardize the ridge regression, then undo the scaling for the step.
    scale = points.std(axis=0) + 1e-9
    z = (points - points.mean(axis=0)) / scale
    lhs = np.dot(z.T, z) + np.eye(z.shape[1])
    rhs = np.dot(z.T, residuals - residuals.mean(axis=0))
    jac = np.linalg.solve(lhs, rhs).T / scale
    if not np.any(jac):
        return None, None

    # Reuse the eigensystem for both proposals, without forming an inverse.
    values, axes = np.linalg.eigh(np.dot(jac.T, jac))
    weights = 1.0 / (np.maximum(values, 0.0) + damping)
    best = np.argmin(np.sum(residuals**2, axis=1))
    gradient = np.dot(jac.T, residuals[best])
    step = np.dot(axes, weights * np.dot(axes.T, gradient))
    factor = axes * np.sqrt(weights / weights.sum())
    return points[best] - step, factor


class JANUS(object):
    """Wrap a continuous `CMAEvolutionStrategy` for residual-guided infill.

    Use `ask` and `tell` here for complete populations. Use the strategy
    directly for termination, logging and results. For nonnegative component
    losses, pass their square roots as residuals.

    A ridge regression estimates the local Jacobian from the last `window`
    observations (default max(80, 4 * popsize)). Once at least half a window
    and a complete generation are available, refit every `interval` generations.
    One injection after a fit refines the best point in the window. Up to a
    `fraction` of the population explores using the same inverse curvature
    until the next fit. Set `fraction` to zero for refinement alone. Positive
    `damping` regularizes both the step and the exploration covariance.
    """

    def __init__(self, es, window=None, interval=4, fraction=0.4, damping=1.0):
        size = es.popsize
        if es.opts['integer_variables']:
            raise ValueError("JANUS requires continuous variables")
        if size < 2:
            raise ValueError("JANUS requires a population of at least two")
        if window is None:
            window = max(80, 4 * size)
        if not isinstance(window, int) or window < size:
            raise ValueError("window must hold at least one population")
        if not isinstance(interval, int) or interval < 1:
            raise ValueError("interval must be a positive integer")
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between zero and one")
        if not np.isfinite(damping) or damping <= 0:
            raise ValueError("damping must be finite and positive")

        self.es = es
        self._history = deque(maxlen=window)
        self._start = max(size, (window + 1) // 2)
        self._interval = interval
        self._explore = min(int(round(size * fraction)), size - 2)
        self._damping = damping
        self._pending = False
        self._proposal = self._factor = None

    def _injections(self):
        es = self.es
        # Preserve existing injections and leave at least one native draw.
        slots = es.popsize - len(es.pop_injection_directions) - len(es.pop_injection_solutions) - 1
        if slots <= 0 or self._factor is None:
            return []
        candidates = [] if self._proposal is None else [self._proposal]
        count = min(slots - len(candidates), self._explore)
        if count:
            noise = np.dot(es.opts['randn'](count, es.N), self._factor.T)
            candidates.extend(es.mean + np.linalg.norm(es._stds_geno) * noise)

        result = []
        radius = np.sqrt(es.N)
        for x in candidates:
            dx = x - es.mean
            norm = es.mahalanobis_norm(dx)
            if np.isfinite(norm):
                result.append(es.mean + dx * (radius / norm) if norm > radius else x)
        return result

    def ask(self):
        """Inject bounded steps in genotype space before asking for one population."""
        if self._pending:
            raise RuntimeError("call tell before asking for the next generation")
        candidates = self._injections()
        if candidates:
            self.es.inject(candidates, force=True)
        points = self.es.ask()
        self._pending = True
        return points

    def tell(self, points, residuals):
        """Report points from `ask` and one finite residual vector per point."""
        es = self.es
        if not self._pending or len(points) != es.popsize or len(residuals) != es.popsize:
            raise ValueError("ask and tell must cover one complete population")
        errors = np.array(residuals, dtype=float)
        if (errors.ndim != 2 or errors.shape[1] == 0 or
                (self._history and errors.shape[1] != len(self._history[-1][1]))):
            raise ValueError("expected nonempty residual vectors of constant length")
        with np.errstate(over='ignore', invalid='ignore'):
            scores = np.sum(errors**2, axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("sum of squared residuals must be finite")

        # Recover the sampled genotypes before tell consumes the archive.
        genes = np.array([es.gp.geno(x, from_bounds=es.boundary_handler.inverse,
                                     archive=es.sent_solutions) for x in points])
        if genes.shape != (es.popsize, es.N) or not np.isfinite(genes).all():
            raise ValueError("invalid points")
        es.tell(points, scores.tolist())
        self._pending = False
        self._history.extend(zip(genes, errors))
        self._proposal = None
        if len(self._history) >= self._start and es.countiter % self._interval == 0:
            xs, rs = zip(*self._history)
            try:
                with np.errstate(over='raise', divide='raise', invalid='raise'):
                    self._proposal, self._factor = _fit(np.asarray(xs), np.asarray(rs),
                                                        self._damping)
            except (np.linalg.LinAlgError, FloatingPointError):
                self._proposal = self._factor = None
