"""JANUS infill for continuous scalar and least-squares objectives.

Fitting an exponential decay illustrates the interface. Each model evaluation
returns a vector of signed errors in the same order as the observations.
The strategy receives the sum of their squares. Evaluate a population
at a time, with one row per candidate and one column per observation.
Check the remaining budget before asking for a complete population.

>>> import cma, numpy as np
>>> from cma.janus import JANUS, _fit
>>> t = np.linspace(0., 2., 9)
>>> observations = 2.0 * np.exp(-0.8 * t)
>>> budget, target = 300, 1e-6
>>> es = cma.CMAEvolutionStrategy([1., 1.5], 0.4,
...         dict(bounds=[0, 4], verbose=-9, seed=42, popsize=6, ftarget=target))
>>> search = JANUS(es)
>>> while not es.stop() and es.countevals + es.popsize <= budget:
...     X = search.ask()
...     assert len(X) == es.popsize and np.all((np.array(X) >= 0) & (np.array(X) <= 4))
...     amplitude, rate = np.asarray(X).T
...     predictions = amplitude[:, None] * np.exp(-rate[:, None] * t)
...     search.tell(X, predictions - observations)
>>> assert es.countevals == es.countiter * es.popsize <= budget
>>> assert es.result.fbest <= target and 'ftarget' in es.stop()
>>> assert np.allclose(es.result.xbest, [2., 0.8], atol=0.02)

The fit favors exploration along the less sensitive coordinate. Constant
residuals give no information, leaving all slots to the strategy.

>>> X = np.array([[1., 0], [-1., 0], [0, 1.], [0, -1.]])
>>> step, factor = _fit(X, X * [4, 1] - [3, 0], 1.)
>>> covariance = np.dot(factor, factor.T)
>>> assert np.allclose(step, [0.75, 0])
>>> assert covariance[0, 0] < covariance[1, 1] and np.isclose(np.trace(covariance), 1)
>>> assert _fit(X, np.ones_like(X), 1.) == (None, None)

With automatic damping, converting the same errors from meters to
millimeters preserves both the step and the exploration covariance.

>>> errors = X * [4, 1] - [3, 0] + 0.2 * X**2
>>> a, L = _fit(X, errors, None)
>>> b, R = _fit(X, 1000 * errors, None)
>>> assert np.allclose(a, b) and np.allclose(np.dot(L, L.T), np.dot(R, R.T))

Before the points span the parameter space, refine only in sampled
directions. Keep all remaining population slots for native sampling.

>>> sites = np.array([[0., 0, 2], [1., 0, 2], [0, 1., 2], [0, 1., 2]])
>>> step, factor = _fit(sites, sites[:, :2] - [0.25, 0.5], 1.)
>>> assert np.allclose(step, [0.25, 0.5, 2.]) and factor is None
>>> assert _fit(sites, sites - sites[0], 1.) == (None, None)

For a scalar objective, use a single callback across generations. The
objective can be negative and need not expose any residuals.

>>> def objective(x):
...     return np.dot(x, x) - 5
>>> janus = JANUS()
>>> opts = dict(seed=5, popsize=6, maxiter=12, verbose=-9, eval_final_mean=False)
>>> xbest, es = cma.fmin2(objective, [1., 1.], 0.3, options=opts, callback=janus.inject)
>>> assert es.countevals == 72
>>> assert len(es.pop_injection_solutions) == 1
>>> janus.inject(es)  # the same generation is ignored
>>> assert len(es.pop_injection_solutions) == 1

Alternatively call the same method just after tell. A new strategy (for
example on restart) gets its own observation history.

>>> es = cma.CMAEvolutionStrategy([1., 1.], 0.3, opts)
>>> while not es.stop():
...     X = es.ask()
...     es.tell(X, [objective(x) for x in X])
...     janus.inject(es)
>>> assert np.allclose(xbest, es.result.xbest) and es.countevals == 72
>>> from cma.janus import _scalar_proposal
>>> X = np.random.RandomState(13).randn(12, 3)
>>> f = np.sum((X - 0.25)**2, axis=1)
>>> assert np.allclose(_scalar_proposal(X, f), 0.25, atol=1e-4)
>>> assert np.allclose(_scalar_proposal(X, f), _scalar_proposal(X, 7 * f - 500))
>>> assert _scalar_proposal(X, np.ones(len(X))) is None
>>> assert _scalar_proposal(np.zeros_like(X), f) is None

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
>>> np.testing.assert_allclose([r for _, r in search._history], np.array(X) - 0.1)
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
    """Fit a projected step and, with full coverage, an exploration factor."""
    # Center on an inverse-error-weighted average so that each observation
    # contributes equally in norm, without discarding residual signs.
    magnitude = np.max(np.abs(residuals))
    if magnitude == 0 or np.all(residuals == residuals[0]):
        return None, None
    errors = residuals / magnitude
    norms = np.linalg.norm(errors, axis=1)
    if norms.min() == 0:
        return None, None
    weights = norms.min() / norms
    weights /= weights.sum()
    dx = points - points[0]
    dr = errors - errors[0]
    dx -= np.dot(weights, dx)
    dr -= np.dot(weights, dr)

    # Restrict the inverse to parameter directions the samples identify.
    u, s, vt = np.linalg.svd(dx, full_matrices=False)
    rank = np.count_nonzero(s > max(dx.shape) * np.finfo(float).eps * s[0])
    if not rank:
        return None, None
    response = np.dot(u[:, :rank].T, dr)
    # Ignore roundoff when the observed change is orthogonal to the fit.
    cutoff = max(dr.shape) * np.finfo(float).eps * np.linalg.norm(dr)
    left, gain, right = np.linalg.svd(response, full_matrices=False)
    keep = gain > cutoff
    if not np.any(keep):
        return None, None
    rhs = np.dot(right[keep], np.dot(weights, errors))
    coeff = np.dot(left[:, keep], rhs / gain[keep])
    proposal = np.dot(weights, points) - np.dot(coeff * s[:rank], vt[:rank])
    if rank < points.shape[1]:
        return proposal, None
    jac = np.dot(response.T / s, vt)
    if damping is not None:
        jac *= magnitude
    values, axes = np.linalg.eigh(np.dot(jac.T, jac))
    values = np.maximum(values, 0.0)
    if damping is None:
        # Relative damping keeps the sampling shape independent of residual units.
        unexplained = dr - np.dot(u, response)
        ratio = np.sum(unexplained**2) / np.sum(dr**2)
        damping = max(1e-6, ratio) * values.mean()
    weights = 1.0 / (values + damping)
    return proposal, axes * np.sqrt(weights / weights.sum())


def _quadratic(z, y):
    """Interpolate g.T z + z.T H z / 2 with the smallest correction to isotropic curvature."""
    n, d = z.shape
    gram = np.matmul(z, z.T)
    trend = np.column_stack((z, 0.5 * np.diag(gram)))
    # The kernel system needs one row per point plus d + 1 trend constraints.
    system = np.zeros((n + d + 1, n + d + 1))
    system[:n, :n] = 0.5 * gram**2
    system[:n, n:] = trend
    system[n:, :n] = trend.T
    coeff = np.linalg.solve(system, np.r_[y, np.zeros(d + 1)])
    g = coeff[n:-1]
    h = np.matmul(z.T, coeff[:n, None] * z) + coeff[-1] * np.eye(d)
    h = (h + h.T) / 2
    error = np.matmul(z, g) + 0.5 * np.sum(np.matmul(z, h) * z, axis=1) - y
    if np.max(np.abs(error)) > 1e-6:
        raise np.linalg.LinAlgError("unstable quadratic interpolation")
    return g, h


def _scalar_proposal(points, scores):
    """Make a damped Gauss-Newton proposal from recent scalar evaluations.

    Fit a local quadratic around the best point. Its positive-curvature
    part gives signed surrogate residuals, independent of the score offset.
    If the data cannot support a stable step, leave the slot to CMA-ES.
    """
    n, d = points.shape
    if n < d + 2 or not np.isfinite(points).all() or not np.isfinite(scores).all():
        return None
    best = np.argmin(scores)
    center = points[best]
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            delta = points - center
            distance = np.sum(delta**2, axis=1)
            order = np.argsort(distance, kind='mergesort')
            # The center fixes the constant term. Limit the remaining data
            # to the number of independent linear and quadratic coefficients.
            cap = d * (d + 3) // 2
            idx = order[distance[order] > 0][:cap]
            if len(idx) < d + 1:
                return None
            dx = delta[idx]
            df = scores[idx] - scores[best]
            scale = df.max()
            if scale <= 0:
                return None
            centered = dx - dx.mean(axis=0)
            basis = np.linalg.cholesky(np.matmul(centered.T, centered) / len(dx))
            z = np.linalg.solve(basis, dx.T).T
            g, h = _quadratic(z, df / scale)
            values, vectors = np.linalg.eigh(h)
            keep = values > max(1e-12, 1e-10 * np.max(np.abs(values)))
            if not keep.any():
                return None

            # In the retained subspace, Q(z) = ||r + J z||^2 - ||r||^2.
            axes = vectors[:, keep].T
            root = np.sqrt(values[keep] / 2)
            jac = root[:, None] * axes
            residual = np.matmul(axes, g) / (2 * root)
            if not np.isfinite(scores[best] - scale * np.matmul(residual, residual)):
                return None
            # Orthogonal rows of J make the damped solve diagonal.
            weights = np.sum(jac**2, axis=1)
            step = np.matmul(-jac.T, residual / (weights + 1e-6 * weights.max()))
            size = np.linalg.norm(step)
            if not np.isfinite(size) or size < 1e-12:
                return None
            step *= min(1.0, np.sqrt(d) / size)
            result = center + np.matmul(basis, step)
            if np.isfinite(result).all() and not np.array_equal(result, center):
                return result
    except (np.linalg.LinAlgError, FloatingPointError):
        return None
    return None


class JANUS(object):
    """Suggest candidates for continuous scalar or least-squares objectives.

    For scalar objectives, pass `JANUS().inject` to `cma.fmin2` as a callback,
    or call `janus.inject(es)` after each `es.tell`. The callback uses sorted
    genotypes and fitness values to interpolate a local quadratic. It proposes
    at most one point every `interval` generations without evaluating the
    objective. The history holds at least max(80, 2 * dimension, popsize)
    observations by default. A new strategy starts a fresh history.

    For least squares, create `search = JANUS(es)` and use `search.ask()`
    and `search.tell(points, residuals)` for complete populations.
    Pass signed residuals unchanged, including negative values and zeros.
    If starting from nonnegative loss components that sum to the objective,
    their square roots can be used as residuals.

    A residual fit uses the last `window` observations (default max(80,
    4 * popsize)) to propose a least-squares step on the affine hull of the
    samples. Once the samples span the parameter space, up to a `fraction`
    of the population explores using the fitted inverse curvature. The
    default damping scales with the unexplained residual variation and
    mean curvature. A positive number fixes the damping in the original
    residual units. Set `fraction` to zero to turn
    off guided exploration. By default, refit every generation for residuals
    and every fourth generation for scalar values. Set `interval` to override.
    """

    def __init__(self, es=None, window=None, interval=None, fraction=0.4, damping=None):
        if window is not None and (not isinstance(window, int) or window < 1):
            raise ValueError("window must be a positive integer")
        if interval is not None and (not isinstance(interval, int) or interval < 1):
            raise ValueError("interval must be a positive integer")
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between zero and one")
        if damping is not None and (not np.isfinite(damping) or damping <= 0):
            raise ValueError("damping must be finite and positive")
        self._window = window
        self._fraction = fraction
        self._requested_interval = interval
        self._damping = damping
        self.es = None
        self._scalar = False
        self._pending = False
        if es is not None:
            self._bind(es, scalar=False)

    def _bind(self, es, scalar):
        size = es.popsize
        if es.opts['integer_variables']:
            raise ValueError("JANUS requires continuous variables")
        if size < 2:
            raise ValueError("JANUS requires a population of at least two")
        window = self._window
        if scalar:
            window = max(window or 80, 2 * es.N, size)
        elif window is None:
            window = max(80, 4 * size)
        elif window < size:
            raise ValueError("window must hold at least one population")
        self.es = es
        self._scalar = scalar
        self._history = deque(maxlen=window)
        self._interval = self._requested_interval or (4 if scalar else 1)
        self._start = max(size, (window + 1) // 2) if scalar else size
        self._explore = min(int(round(size * self._fraction)), size - 2)
        self._last_iteration = 0
        self._proposal = self._factor = None

    def _slots(self):
        # Preserve existing injections and leave at least one native draw.
        es = self.es
        return es.popsize - len(es.pop_injection_directions) - len(es.pop_injection_solutions) - 1

    def _inject(self, candidates):
        es = self.es
        result = []
        radius = np.sqrt(es.N)
        for x in candidates:
            dx = x - es.mean
            norm = es.mahalanobis_norm(dx)
            if np.isfinite(norm):
                result.append(es.mean + dx * (radius / norm) if norm > radius else x)
        if result:
            es.inject(result, force=True)

    def inject(self, es):
        """Process scalar scores once per generation, after tell or as an fmin2 callback."""
        if self._pending or (self.es is not None and not self._scalar and self._history):
            raise ValueError("use separate JANUS instances for scalar and residual objectives")
        if es is not self.es or not self._scalar:
            self._bind(es, scalar=True)
        if es.countiter == self._last_iteration:
            return
        if len(es.pop_sorted) != len(es.fit.fit):
            raise ValueError("expected one fitness per sorted genotype")
        self._last_iteration = es.countiter
        self._history.extend(zip(np.array(es.pop_sorted, copy=True), es.fit.fit))
        if len(self._history) < self._start or es.countiter % self._interval or self._slots() <= 0:
            return
        points, scores = zip(*self._history)
        x = _scalar_proposal(np.asarray(points, dtype=float), np.asarray(scores, dtype=float))
        if x is not None:
            self._inject([x])

    def ask(self):
        """Inject bounded steps in genotype space before asking for one population."""
        if self.es is None or self._scalar:
            raise ValueError("use JANUS(es) for the residual interface")
        if self._pending:
            raise RuntimeError("call tell before asking for the next generation")
        es = self.es
        slots = self._slots()
        if slots > 0 and (self._proposal is not None or self._factor is not None):
            candidates = [] if self._proposal is None else [self._proposal]
            count = min(slots - len(candidates), self._explore)
            if count and self._factor is not None:
                noise = np.dot(es.opts['randn'](count, es.N), self._factor.T)
                candidates.extend(es.mean + np.linalg.norm(es._stds_geno) * noise)
            self._inject(candidates)
        points = self.es.ask()
        self._pending = True
        return points

    def tell(self, points, residuals):
        """Report signed residuals, preserving their signs for the Jacobian fit."""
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
