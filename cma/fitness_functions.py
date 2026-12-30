# -*- coding: utf-8 -*-
"""versatile container for test objective functions.

For the time being this is probably best used like::

    from cma.fitness_functions import ff

"""

from __future__ import (absolute_import, division, print_function,
                        )  # unicode_literals, with_statement)
# from __future__ import collections.MutableMapping
# does not exist in future, otherwise Python 2.5 would work, since 0.91.01

sum_ = sum  # sum becomes np.sum (for legacy reasons)

import warnings as _warnings
from .warnings_and_exceptions import deliver_warning as _deliver_warning
import numpy as np
# arange, cos, size, eye, inf, dot, floor, outer, zeros, linalg.eigh,
# sort, argsort, random, ones,...
from numpy import array, dot, isscalar, sum  # sum is not needed
# from numpy import inf, exp, log, isfinite
from .transformations import Rotation
from .utilities import utils
from .utilities.utils import rglen
del (division, print_function, absolute_import,
     )  # unicode_literals, with_statement)

# $Source$  # according to PEP 8 style guides, but what is it good for?
# $Id: fitness_functions.py 4150 2015-03-20 13:53:36Z hansen $
# bash $: svn propset svn:keywords 'Date Revision Id' fitness_functions.py

from . import bbobbenchmarks
BBOB = bbobbenchmarks  # for backwards compatibility
from .fitness_transformations import rotate  #, ComposedFunction, Function

_logspaces = {1: np.asarray([1.])}  # the array value could be cond, but 1. is backwards compatible
def logspace(dimension, condition_number):
    try:
        return _logspaces[dimension, condition_number]
    except KeyError:
        pass
    if dimension == 1:
        return _logspaces[1]
    try:  # not really necessary, catches np.logspace not working
        _logspaces[dimension, condition_number] = np.logspace(0, np.log10(condition_number), dimension)
        assert np.isclose(_logspaces[dimension, condition_number],
                        condition_number**(np.arange(dimension) / (dimension - 1))
                        ), _logspaces[dimension, condition_number]
    except Exception:  # when np.logspace doesn't work properly :-)
        _logspaces[dimension, condition_number] = condition_number**(
                                                    np.arange(dimension) / (dimension - 1))
    return _logspaces[dimension, condition_number]

def elli(x, cond=1e6):
    """unbound test function, needed to test multiprocessor, as long
    as the other test functions are defined within a class and
    only accessable via the class instance"""
    return np.dot(logspace(len(x), cond), np.asarray(x)**2)
def sphere(x):
    x = np.asarray(x)
    return np.dot(x, x)

def _iqr(x):
    x = sorted(x)
    i1 = int(len(x) / 4)
    i3 = int(3*len(x) / 4)
    return x[i3] - x[i1]

class FitnessFunctions(object):  # TODO: this class is not necessary anymore? But some effort is needed to change it
    """collection of objective functions.

    """
    evaluations = 0  # number of calls or any other practical use
    def __init__(self):
        """"""
    @property  # avoid pickle and multiprocessing error
    def BBOB(self):
        return bbobbenchmarks
    try: BBOB.__doc__ = bbobbenchmarks.__doc__
    except Exception: pass  # in Python 2 __doc__ is readonly

    def rot(self, x, fun, rot=1, args=()):
        """returns ``fun(rotation(x), *args)``, ie. `fun` applied to a rotated argument"""
        if len(np.shape(array(x))) > 1:  # parallelized
            res = []
            for x in x:
                res.append(self.rot(x, fun, rot, args))
            return res

        if rot:
            return fun(rotate(x, *args))
        else:
            return fun(x)
    def somenan(self, x, fun, p=0.1):
        """returns sometimes np.nan, otherwise fun(x)"""
        if np.random.rand(1) < p:
            return np.nan
        else:
            return fun(x)

    def epslow(self, fun, eps=1e-7, Neff=lambda x: int(len(x)**0.5)):
        return lambda x: fun(x[:Neff(x)]) + eps * np.mean(x**2)

    def rand(self, x):
        """Random test objective function"""
        return np.random.random(1)[0]
    def linear(self, x):
        return -x[0]
    def lineard(self, x):
        if 1 < 3 and any(array(x) < 0):
            return np.nan
        if 1 < 3 and sum([(10 + i) * x[i] for i in rglen(x)]) > 50e3:
            return np.nan
        return -sum(x)
    def sphere(self, x, xoffset=None, effective_dimensions=None):
        """Sphere (norm squared) test objective function.

        The optimum is at ``-xoffset=0``.

        `effective_dimensions` can be an `int` or a ratio ``-> max(1, int(ratio
        * len(x)))``.

        See also `cma.ff.noisysphere`,
        `cma.fitness_transformations.NoisyFitness`,
        `cma.fitness_transformations.LowEffectiveDimension` and
        `cma.fitness_transformations.NeutralVariables`.
        """
        x = np.asarray(x)
        if effective_dimensions is not None:
            if isinstance(effective_dimensions, int):
                x = x[:effective_dimensions]
            elif effective_dimensions < 1:
                x = x[:max((1, int(effective_dimensions * len(x))))]
        # float(.) takes 1.5% additional time
        return float(np.sum(np.square(x if xoffset is None else x + xoffset)))
    def subspace_sphere(self, x, visible_ratio=0.5, same_subspace=False):
        """random subspace sphere function, may be very difficult to solve

        when the subspace changes with each evaluation.
        
        `same_subspace` determines for how many evaluations the subspace remains
        the same, `True` means always. The call ``subspace_sphere('new
        subspace')`` resets the subspace such that a callback to `fmin2` like::

            fun = func_tools.partial(cma.ff.subspace_sphere, same_subspace=True)
            mod = 1
            cma.fmin2(..., callback=lambda es: (es.countiter % mod) or fun('new subspace'))

        would reset the subspace every ``mod`` iterations.

        Caveat: the `same_subspace` parameter has not been thoroughly tested.

        >>> import functools, cma
        >>> fun = functools.partial(cma.ff.subspace_sphere, same_subspace=True)
        >>> val = fun(range(200))
        >>> assert fun(range(200)) == val, val  # fun does not change the subspace
        >>> perm = cma.ff._subspace_sphere_permutation
        >>> val2 = cma.ff.subspace_sphere(range(200))  # changes the subspace
        >>> assert perm is not cma.ff._subspace_sphere_permutation
        >>> perm = cma.ff._subspace_sphere_permutation
        >>> assert fun(range(200)) == val2  # fun does not change the subspace
        >>> assert perm is cma.ff._subspace_sphere_permutation
        >>> fun('new subspace')
        >>> assert perm is not cma.ff._subspace_sphere_permutation

        """
        # here we could use an init function, that is this would
        # preferably be a class
        if not hasattr(self, '_subspace_sphere_count'):
            self._subspace_sphere_count = 0
            self._subspace_sphere_changed_count = -np.inf
        if utils.is_str(x) and x.startswith('new'):
            self._subspace_sphere_permutation = np.random.permutation(
                len(self._subspace_sphere_permutation))
            self._subspace_sphere_changed_count = self._subspace_sphere_count
            return
        self._subspace_sphere_count += 1
        if not hasattr(self, '_subspace_sphere_permutation') or (
            same_subspace is not True and (
                self._subspace_sphere_changed_count < 
                    same_subspace + self._subspace_sphere_count)):
            m = max((1, int(visible_ratio * len(x))))
            self._subspace_sphere_permutation = np.random.permutation(len(x))[:m]
            self._subspace_sphere_changed_count = self._subspace_sphere_count
        x = np.asarray(x)[self._subspace_sphere_permutation]
        return float(np.dot(x, x))
    def pnorm(self, x, p=0.5):
        return sum(np.abs(x)**p)**(1./p)
    def grad_sphere(self, x, *args):
        return 2*np.asarray(x)
    def grad_to_one(self, x, *args):
        return np.asarray(x) - 1
    def sphere_pos(self, x):
        """Sphere (squared norm) test objective function"""
        # return np.random.rand(1)[0]**0 * sum(x**2) + 1 * np.random.rand(1)[0]
        c = 0.0
        if x[0] < c:
            return np.nan
        x = np.asarray(x)
        return -c**2 + np.dot(x, x)
    def spherewithoneconstraint(self, x):
        return np.dot(x, x) if x[0] > 1 else np.nan
    def elliwithoneconstraint(self, x, idx=(-1,)):
        """rotated ellipsoid, `np.nan` if not all ``x[idx] > 1``

        >>> import cma, numpy as np
        >>> assert cma.ff.elliwithoneconstraint([0, 2]) == cma.ff.ellirot([0, 2])
        >>> assert np.isnan(cma.ff.elliwithoneconstraint([2, 0]))

        """
        return self.ellirot(x) if np.all(array(x)[list(idx)] > 1) else np.nan

    def spherewithnconstraints(self, x):
        return np.dot(x, x) if all(array(x) > 1) else np.nan
    # zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz
    def noisysphere(self, x, noise=2.10e-9, cond=1.0, noise_offset=0.10):
        """``noise/len(x)`` is the multiplicative, `noise_offset` is the additive factor.

        noise=10 does not work with default popsize,
        ``cma.NoiseHandler(dimension, 1e7)`` helps.

        See also `cma.fitness_transformations.NoisyFitness`.
        """
        return self.elli(x, cond=cond) * np.exp(0 + noise * np.random.randn() / len(x)) + noise_offset * np.random.rand()
    def spherew(self, x):
        """Sphere (squared norm) with sum x_i = 1 test objective function"""
        # return np.random.rand(1)[0]**0 * sum(x**2) + 1 * np.random.rand(1)[0]
        # s = sum(abs(x))
        # return sum((x/s+0)**2) - 1/len(x)
        # return sum((x/s)**2) - 1/len(x)
        return -0.01 * x[0] + abs(x[0])**-2 * np.dot(x[1:], x[1:])
    def epslowsphere(self, x, eps=1e-7, Neff=lambda x: int(len(x)**0.5)):
        """TODO: define as wrapper"""
        return np.mean(x[:Neff(x)]**2) + eps * np.mean(x**2)
    def partsphere(self, x):
        """Sphere (squared norm) test objective function"""
        self.evaluations += 1
        # return np.random.rand(1)[0]**0 * sum(x**2) + 1 * np.random.rand(1)[0]
        dim = len(x)
        x = array([x[i % dim] for i in range(2 * dim)])
        N = 8
        # i = self.evaluations % dim
        # f = sum(x[i:i + N]**2)
        f = sum(x[np.random.randint(dim, size=N)]**2)
        return f
    def sectorsphere(self, x):
        """asymmetric Sphere (squared norm) test objective function"""
        y = x[x < 0]
        return np.dot(x, x) + (1e6 - 1) * np.dot(y, y)
    def cornersphere(self, x):
        """Sphere (squared norm) test objective function constraint to the corner"""
        nconstr = len(x) - 0
        if any(x[:nconstr] < 1):
            return np.nan
        return np.dot(x, x) - nconstr
    def cornerelli(self, x):
        """ """
        if any(x < 1):
            return np.nan
        return self.elli(x) - self.elli(np.ones(len(x)))
    def cornerellirot(self, x):
        """ """
        if any(x < 1):
            return np.nan
        return self.ellirot(x)
    def normalSkew(self, f):
        N = np.random.randn(1)[0]**2
        if N < 1:
            N = f * N  # diminish blow up lower part
        return N
    def noiseC(self, x, func=sphere, fac=10, expon=0.8):
        f = func(self, x)
        N = np.random.randn(1)[0] / np.random.randn(1)[0]
        return max(1e-19, f + (float(fac) / len(x)) * f**expon * N)
    def noise(self, x, func=sphere, fac=10, expon=1):
        f = func(self, x)
        # R = np.random.randn(1)[0]
        R = np.log10(f) + expon * abs(10 - np.log10(f)) * np.random.rand(1)[0]
        # sig = float(fac)/float(len(x))
        # R = log(f) + 0.5*log(f) * random.randn(1)[0]
        # return max(1e-19, f + sig * (f**np.log10(f)) * np.exp(R))
        # return max(1e-19, f * np.exp(sig * N / f**expon))
        # return max(1e-19, f * normalSkew(f**expon)**sig)
        return f + 10**R  # == f + f**(1+0.5*RN)
    def cigar(self, x, rot=0, cond=1e6, noise=0):
        """Cigar test objective function"""
        if rot:
            x = rotate(x)
        x = [x] if isscalar(x[0]) else x  # scalar into list
        f = [(x[0]**2 + cond * np.dot(x[1:], x[1:])) * np.exp(noise * np.random.randn(1)[0] / len(x)) for x in x]
        return f if len(f) > 1 else f[0]  # 1-element-list into scalar
    def grad_cigar(self, x, *args):
        grad = 2 * 1e6 * np.array(x)
        grad[0] /= 1e6
        return grad
    def diagonal_cigar(self, x, cond=1e6):
        axis = np.ones(len(x)) / len(x)**0.5
        proj = dot(axis, x) * axis
        s = np.dot(proj, proj)
        y = x - proj
        s += cond * np.dot(y, y)
        return s
    def tablet(self, x, cond=1e6, rot=0):
        """Tablet test objective function, x may be a list of solutions"""
        x = np.asarray(x)
        if rot and rot is not ff.tablet:
            x = rotate(x)
        x = [x] if isscalar(x[0]) else x  # scalar into list
        f = [cond * x[0]**2 + np.dot(x[1:], x[1:]) for x in x]
        return f if len(f) > 1 else f[0]  # 1-element-list into scalar
    def grad_tablet(self, x, *args):
        grad = 2 * np.array(x)
        grad[0] *= 1e6
        return grad
    def cigtab(self, y):
        """Cigtab test objective function"""
        X = [y] if isscalar(y[0]) else y
        f = [1e-4 * x[0]**2 + 1e4 * x[1]**2 + np.dot(x[2:], x[2:]) for x in X]
        return f if len(f) > 1 else f[0]
    def cigtab2(self, x, condition=1e8, n_axes=None):
        """cigtab with 1 + 5% long and short axes.

        `n_axes: int`, if > 0, sets the number of long as well as short
        axes to `n_axes`, respectively.
        """
        m = n_axes or 1 + len(x) // 20
        x = np.asarray(x)
        f = sum(x[m:-m]**2)
        f += condition**0.5 * sum(x[:m]**2)
        f += condition**-0.5 * sum(x[-m:]**2)
        return f
    def twoaxes(self, y, cond=1e6):
        """Cigtab test objective function"""
        X = [y] if isscalar(y[0]) else y
        N2 = len(X[0]) // 2
        f = [cond * sum(x[0:N2]**2) + sum(x[N2:]**2) for x in X]
        return f if len(f) > 1 else f[0]
    def ellirot(self, x, cond=1e6):
        return ff.elli(np.asarray(x), 1, cond=cond)
    def hyperelli(self, x):
        N = len(x)
        return sum((np.arange(1, N + 1) * x)**2)
    def halfelli(self, x):
        l = len(x) // 2
        felli = self.elli(x[:l])
        return felli + 1e-8 * sum(x[l:]**2)
    def elli(self, x, rot=0, xoffset=0, cond=1e6, actuator_noise=0.0, beta_noise=0, both=False):
        """Ellipsoid test objective function"""
        if not isscalar(x[0]):  # parallel evaluation
            return [self.elli(xx, rot, xoffset, cond, actuator_noise, beta_noise, both) for xx in x]  # could save 20% overall
        x = np.asarray(x)
        N = len(x)
        if rot:
            x = rotate(x)
        if actuator_noise:
            x = x + actuator_noise * np.random.randn(N)

        ftrue = np.dot(logspace(N, cond), (x + xoffset)**2) \
                if N > 1 else (x[0] + xoffset)**2
        # felli = ftrue + 1*np.random.randn() / (1e-30 +  # Cauchy noise
        #                                           np.abs(np.random.randn()))**0
        if beta_noise == 0:
            return ftrue  # + np.random.randn()
        alpha = 0.49 + 1. / N
        felli = np.random.rand()**beta_noise * ftrue * \
                max(1, (10.**9 / (ftrue + 1e-99))**(alpha * np.random.rand()))
        if both:
            return (felli, ftrue)
        return felli
    def ellihalfrot(self, x, frac=0.5, cond1=1e6, cond2=1e6):
        """return ellirot(x[:N2]) + elli(x[N2:]) where ``N2`` is roughly ``frac*len(x)``"""
        x = np.asarray(x)
        N2 = max((2, int(frac * len(x))))
        if len(x) <= N2:
            s = 0
        elif len(x) - N2 == 1:
            s = x[-1]**2
        else:
            s = self.elli(x[N2:], cond=cond2)
        return s + self.elli(x[0:N2], rot=1, cond=cond1)
    def grad_elli(self, x, *args):
        cond = 1e6
        N = len(x)
        return 2 * cond**(np.arange(N) / (N - 1.)) * np.asarray(x)
    def fun_as_arg(self, x, *args):
        """``fun_as_arg(x, fun, *more_args)`` calls ``fun(x, *more_args)``.

        Use case::

            fmin(cma.fun_as_arg, args=(fun,), gradf=grad_numerical)

        calls fun_as_args(x, args) and grad_numerical(x, fun, args=args)

        """
        fun = args[0]
        more_args = args[1:] if len(args) > 1 else ()
        return fun(x, *more_args)
    def grad_numerical(self, x, func, epsilon=None):
        """symmetric gradient"""
        eps = 1e-8 * (1 + abs(x)) if epsilon is None else epsilon
        grad = np.zeros(len(x))
        ei = np.zeros(len(x))  # float is 1.6 times faster than int
        for i in rglen(x):
            ei[i] = eps[i]
            grad[i] = (func(x + ei) - func(x - ei)) / (2*eps[i])
            ei[i] = 0
        return grad
    def elliconstraint(self, x, cfac=1e8, tough=True, cond=1e6):
        """ellipsoid test objective function with "constraints"

        >>> import cma, numpy as np
        >>> x = np.array([-1.0, 0.0])  # feasible, and on the boundary
        >>> assert cma.ff.elliconstraint(x) == cma.ff.elli(x[::-1])
        >>> assert cma.ff.elliconstraint(x + 1) > 1e8  # infeasible

        """
        N = len(x)
        f = np.dot(logspace(N, cond), x[-1::-1]**2)
        cvals = (x[0] + 1,
                 x[0] + 1 + 100 * x[1],
                 x[0] + 1 - 100 * x[1])
        if tough:
            f += cfac * sum([max(0, c) for c in cvals])
        else:
            f += cfac * sum([max(0, c + 1e-3)**2 for c in cvals])
        return f
    def rosen(self, x, alpha=1e2, exponent=2):
        """Rosenbrock test objective function, x0=0"""
        x = [x] if isscalar(x[0]) else x  # scalar into list
        x = np.asarray(x)

        f = [sum(alpha * (np.abs(x[:-1]**2 - x[1:])**exponent if exponent % 2
                          else (x[:-1]**2 - x[1:])**exponent)
                 + (1. - x[:-1])**2) for x in x]
        return f if len(f) > 1 else f[0]  # 1-element-list into scalar
    def rosen0(self, x, alpha=1e2):
        """Rosenbrock test objective function with optimum in all-zeros, x0=-1"""
        x1 = np.asarray(x) + 1
        return sum(alpha * (x1[:-1]**2 - x1[1:])**2 + x[:-1]**2)
    def grad_rosen(self, x, *args):
        N = len(x)
        grad = np.zeros(N)
        grad[0] = 2 * (x[0] - 1) + 200 * (x[1] - x[0]**2) * -2 * x[0]
        i = np.arange(1, N - 1)
        grad[i] = 2 * (x[i] - 1) - 400 * (x[i+1] - x[i]**2) * x[i] + 200 * (x[i] - x[i-1]**2)
        grad[N-1] = 200 * (x[N-1] - x[N-2]**2)
        return grad
    def rosen_chained(self, x, alpha=1e2):
        x = [x] if isscalar(x[0]) else x  # scalar into list
        f = [(1. - x[0])**2 + sum(alpha * (x[:-1]**2 - x[1:])**2) for x in x]
        return f if len(f) > 1 else f[0]  # 1-element-list into scalar
    def dixonprice(self, x):
        """Dixon-Price function.

        The function has a local attractor at ``[1/3, 0, ..., 0]`` which
        starts to dominate for dimensions larger than about five. The
        global optimum is ``[1, 0.70710678, ...]`` with the limit of 1/2
        for increasing index.

        >>> import cma
        >>> def xstar(n):
        ...     return [2**-((2**i - 2) / 2**i) for i in range(1, n + 1)]
        >>> assert cma.ff.dixonprice(xstar(4)) < 1e-11, cma.ff.dixonprice(xstar(4))

        see https://al-roomi.org/benchmarks/unconstrained/n-dimensions/236-dixon-price-s-function
        """
        x = np.asarray(x)
        idx = np.arange(1, len(x))
        return (x[0] - 1)**2 + np.dot(idx + 1, (2 * x[idx]**2 - x[idx-1])**2)
    def diffpow(self, x, rot=0):
        """Diffpow test objective function"""
        N = len(x)
        if rot:
            x = rotate(x)
        return sum(np.abs(x)**(2. + 4.*np.arange(N) / (N - 1.)))**0.5
    def rosenelli(self, x):
        N = len(x)
        Nhalf = int((N + 1) / 2)
        return self.rosen(x[:Nhalf]) + self.elli(x[Nhalf:], cond=1)
    def ridge(self, x, expo=2, factor=100):
        x = [x] if isscalar(x[0]) else x  # scalar into list
        f = [x[0] + factor * np.dot(x[1:], x[1:])**(expo / 2.) for x in x]
        return f if len(f) > 1 else f[0]  # 1-element-list into scalar
    def ridgeopt(self, x, ridge_exponent=1, factor=100, exponent0=2):
        """ridge with optimum in zero, by default a sharp ridge, namely return

        ``(x[0]**2)**(2/2) + 100 * sum(x[1:]**2)**(1/2)``. In general, return
        ``(x[0]**2)**(exponent0 / 2) + 100 * sum(x[1:]**2)**(ridge_exponent / 2)``.

        The exponents reflect the respective shapes with increasing ``|x|``,
        like 1 for linear, 2 for quadratic, and 0.5 for square root.

        See also `ridgeoncircle`.
        """
        x = np.asarray(x)
        return (x[0]**2)**(exponent0 / 2) + factor * np.dot(x[1:], x[1:])**(ridge_exponent / 2)
    def zakharov(self, x, lin2coeff=0.5**2, lin4coeff=0.5**4):
        """sphere function with a mild overlay of a flat smooth ridge with steep flanks"""
        x = np.asarray(x)
        d = np.dot(np.arange(1, len(x) + 1), x)  # = sum i * xi
        return np.dot(x, x) + lin2coeff * d**2 + lin4coeff * d**4
    def ridgecircle(self, x, expo=0.5):
        """deprecated, see `ridgeoncircle`"""
        if _deliver_warning(self, 'ridgecircle deprecated', max_warns=1):
            _warnings.warn("`ridgecircle` is deprecated, see `ridgeoncircle` instead. "
                "\nTo almost replicate this function (up to |x|^2/n/2 - 0.5), use"
                "\n``functools.partial(cma.ff.ridgeoncircle, expo=1/2, factor=1, inner_expo=2)``."
                + _deliver_warning.message(),
                FutureWarning)
        a = len(x)
        s = sum(x**2)
        return ((s - a)**2)**(expo / 2) + s / a + sum(x) / a
    def ridgeoncircle(self, x, expo=1, factor=100, inner_expo=1):
        """A sharp ridge on the hypersphere surface with ``xopt = -1``

        and ``f(xopt) = 0``. The ridge surface is at the radius ``r = sqrt(n)``.

        This is an implementation of `happycat` with a richer and more intuitive
        parametrization and different defaults. The function is composed of
        three different terms. Conceptually, while omitting an appropriate
        weighting of terms, we have with decreasing relevance::

            f(x) = ||x| - r| + linear(x) + |x|^2

        where ``|.|`` means Eucledian norm or absolute value. The purpose of the
        last term is to prevent domination of the linear term when ``|x| >
        r``.

        ``expo = 1`` is the exponent for ``||x| - r|``. The `happycat` default
        is 1/4 (``alpha == 1/8``).

        ``factor = 100`` weighs the towards-ridge component in comparison to the
        position-along-the-ridge component. By construction, df/dx of the latter
        converges to zero when approaching the optimum, whereas the former
        remains constant when ``expo == 1`` and diverges when ``expo < 1``. This
        discrepancy between vanishing and nonvanishing (potentially infinite)
        gradients makes this function difficult to solve. For the `happycat`,
        this factor is not parametrized but equals in effect ``2 * sqrt(n)``,
        see below.

        ``inner_expo = 1`` is the exponent for both, ``|x|`` and r in the first
        term. It creates an implicit `factor` multiplier which is, close to the
        ridge, about ``inner_expo * sqrt(n)**(inner_expo - 1)``, hence 1 by
        default. The `happycat` default is 2 which makes the `factor` multiplier
        ``2 * sqrt(n)`` and different dimensions slightly incomparable.

        Details
        -------
        The most interesting parameter range is probably like 1 <= factor <=
        1000 and 0.5 <= expo <= 1.5. SLSQP succeeds to get close to the optimum
        with expo >= 1.5 and, with expo <= 1, fails when factor >= 10 or expo <=
        0.8.

        This function can be considered as a nonstraight version of `ridgeopt`.
        The vanishing gradient along the ridge due to the quadratic nature
        of the hypersphere surface is analogous to ``exponent0 = 2`` for
        `ridgeopt`.

        The `inner_expo` does not cancel `expo`, because the argument becomes
        zero at the optimum only for the latter. The idea that these exponents
        cancel might have lead to the default parameter choice for alpha of the
        original Happycat function.

        As by default, with expo=1 and factor=100, this looks quite similar to
        "the curve fitting problem".

        ``functools.partial(cma.ff.ridgeoncircle, expo=1/2, factor=1,
        inner_expo=2)`` instantiates `ridgecircle` up to a missing ``|x|^2/n/2 -
        0.5`` which is zero at ``-1``. The `happycat` is instantiated below. The
        ``expo=0.25`` makes the Happycat much more difficult by default.

        >>> import cma
        >>> val = cma.ff.ridgeoncircle([-1.01, -1.02])
        >>> assert 2.12318 < val < 2.12319, val  # ~ 100 * 0.02
        >>> import functools  # instantiate the happycat function
        >>> happycat = functools.partial(cma.ff.ridgeoncircle,
        ...                              expo=0.25, factor=1, inner_expo=2)
        >>> assert happycat([-1.2,3,4]) == cma.ff.happycat([-1.2,3,4])
        >>> assert val != happycat([-1.01, -1.02]), val

        """
        x, n, ie = np.asarray(x), len(x), inner_expo / 2
        s2 = np.sum(x**2)
        s2r2 = (s2**ie - n**ie)**2  # square avoids using np.abs
        return float(factor * s2r2**(expo / 2) + np.sum(x) / n + (s2 + n) / n / 2)
    def happycat(self, x, alpha=1. / 8):
        """a difficult sharp ridge type function on a circle with ``xopt == -1``.

        See `ridgeoncircle` for a more accessible implementation.

        Reference: Beyer & Finck 2012, Happycat - a simple function class where
        well-known direct search algorithms do fail.
        """
        s = sum(np.asarray(x)**2)
        return ((s - len(x))**2)**alpha + (s / 2 + sum(x)) / len(x) + 0.5
    def flat(self, x):
        return 1
        return 1 if np.random.rand(1) < 0.9 else 1.1
        return np.random.randint(1, 30)
    def bohachevsky(self, x, version=1):
        """a moderately difficult multimodal function with global structure,

        generalized from 2-D like the Rosenbrock function. The search domain is
        [-100, 100].

        See https://www.sfu.ca/~ssurjano/boha.html
        """
        x = np.asarray(x)
        n1 = len(x) - 1
        pi3 = 3 * np.pi
        pi4 = 4 * np.pi
        if version == 2:  # simpler version?
            return np.sum(x[:n1]**2 + 2 * x[1:]**2  # somewhat faster than sum(.) + sum(.)
                          - 0.3 * np.cos(pi3 * x[:n1]) * np.cos(pi4 * x[1:])) + n1 * 0.3
        elif version == 3:  # simplest version
            return np.sum(x[:n1]**2 + 2 * x[1:]**2
                          - 0.3 * np.cos(pi3 * x[:n1] + pi4 * x[1:])) + n1 * 0.3
        return np.sum(x[:n1]**2 + 2 * x[1:]**2 - 0.3 * np.cos(pi3 * x[:n1])
                      - 0.4 * np.cos(pi4 * x[1:])) + n1 * 0.7
    def branin(self, x):
        """Branin function in [0, 15]**2, with the optimal value zero.

        The first variable is shifted by 5, from the usual [-5, 10].

        >>> import cma, numpy as np
        >>> for x in ([5 - np.pi, 12.275], [5 + np.pi, 2.275], [5 + 3 * np.pi, 2.475]):
        ...     assert abs(cma.ff.branin(x)) < 1e-6

        """
        y = x[1]
        x = x[0] - 5
        return (y - 5.1 * x**2 / 4 / np.pi**2 + 5 * x / np.pi - 6)**2 + 10 * (1 - 1 / 8 / np.pi) * np.cos(x) + 10 - 0.397887357729738160000
    def goldsteinprice(self, x):
        x1 = x[0]
        x2 = x[1]
        return (1 + (x1 + x2 + 1)**2 * (19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2)) * (
                30 + (2 * x1 - 3 * x2)**2 * (18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2)) - 3
    def griewank(self, x):
        """with search range [-5, 5] instead of [-600, 600]"""
        x = (600. / 5) * np.asarray(x)
        return 1 - np.prod(np.cos(x / np.sqrt(1. + np.arange(len(x))))) + sum(x**2) / 4e3
    def levy(self, x):
        """a rather benign multimodal function.

        xopt == ones, fopt == 0.0
        """
        w = 1 + (np.asarray(x) - 1) / 4
        del x
        f = np.sin(np.pi * w[0])**2
        f += (w[-1] - 1)**2 * (1 + np.sin(2 * np.pi * w[-1])**2)
        w = w[1:-1]
        return f + sum((w - 1)**2 * (1 + 10 * np.sin(np.pi * w + 1)**2))
    def absplussin(self, x):
        """multimodal function with the global optimum at x_i = -1.152740846"""
        x = np.asarray(x)
        s = sum(np.abs(x)**0.8 + 5 * np.sin(x**3))
        #                      1234567890123456789012345
        return s + len(x) * (3.8757622790462818881784197)

    def rastrigin(self, x):
        """Rastrigin test objective function"""
        if not isscalar(x[0]):
            N = len(x[0])
            return [10 * N + sum(xi**2 - 10 * np.cos(2 * np.pi * xi)) for xi in x]
            # return 10*N + sum(x**2 - 10*np.cos(2*np.pi*x), axis=1)
        N = len(x)
        return 10 * N + sum(x**2 - 10 * np.cos(2 * np.pi * x))
    def schaffer(self, x):
        """ Schaffer function x0 in [-100..100]"""
        N = len(x)
        s = x[0:N - 1]**2 + x[1:N]**2
        return sum(s**0.25 * (np.sin(50 * s**0.1)**2 + 1))

    def schwefelelli(self, x):
        s = 0
        f = 0
        for i in rglen(x):
            s += x[i]
            f += s**2
        return f
    def schwefelmult(self, x, pen_fac=1e4):
        """multimodal Schwefel function with domain -500..500"""
        y = [x] if isscalar(x[0]) else x
        N = len(y[0])
        f = array([418.9829 * N - 1.27275661e-5 * N - sum(x * np.sin(np.abs(x)**0.5))
                + pen_fac * sum((abs(x) > 500) * (abs(x) - 500)**2) for x in y])
        return f if len(f) > 1 else f[0]
    def schwefel2_22(self, x):
        """Schwefel 2.22 function"""
        return sum(np.abs(x)) + np.prod(np.abs(x))
    def optprob(self, x):
        n = np.arange(len(x)) + 1
        f = n * x * (1 - x)**(n - 1)
        return sum(1 - f)
    def lincon(self, x, theta=0.01):
        """ridge like linear function with one linear constraint"""
        if x[0] < 0:
            return np.nan
        return theta * x[1] + x[0]
    def rosen_nesterov(self, x, rho=100):
        """needs exponential number of steps in a non-increasing
        f-sequence.

        x_0 = (-1,1,...,1)
        See Jarre (2011) "On Nesterov's Smooth Chebyshev-Rosenbrock
        Function"

        """
        f = 0.25 * (x[0] - 1)**2
        f += rho * sum((x[1:] - 2 * x[:-1]**2 + 1)**2)
        return f
    def powel_singular(self, x):
        """Powell singular function plus one, optimum in all-zeros.

        >>> import cma
        >>> assert cma.ff.powel_singular([0, 0, 0, 0]) == 1
        >>> assert cma.ff.powel_singular([3, -1, 0, 1]) == 216  # the usual x0

        """
        # ((8 * np.sin(7 * (x[i] - 0.9)**2)**2 ) + (6 * np.sin()))
        res = np.sum([(x[i - 1] + 10 * x[i])**2 + 5 * (x[i + 1] - x[i + 2])**2 +
                      (x[i] - 2 * x[i + 1])**4 + 10 * (x[i - 1] - x[i + 2])**4
                      for i in range(1, len(x) - 2)])
        return 1 + res
    def styblinski_tang(self, x):
        """in [-5, 5]
        found also in Lazar and Jarre 2016, optimum in f(-2.903534...)=0
        """
        # x_opt = N * [-2.90353402], seems to have essentially
        # (only) 2**N local optima
        return (39.1661657037714171054273576010019 * len(x))**1 + \
               sum(x**4 - 16 * x**2 + 5 * x) / 2

    def trid(self, x):
        return sum((x-1)**2) - sum(x[:-1] * x[1:])

    def bukin(self, x):
        """Bukin function from Wikipedia, generalized simplistically from 2-D.

        http://en.wikipedia.org/wiki/Test_functions_for_optimization"""
        s = 0
        for k in range((1+len(x)) // 2):
            z = x[2 * k]
            y = x[min((2*k + 1, len(x)-1))]
            s += 100 * np.abs(y - 0.01 * z**2)**0.5 + 0.01 * np.abs(z + 10)
        return s

    def xinsheyang2(self, x, termination_friendly=True):
        """a multimodal function which is rather unsolvable in larger dimension.

        >>> import functools
        >>> import numpy as np
        >>> import cma
        >>> f = functools.partial(cma.ff.xinsheyang2, termination_friendly=False)
        >>> X = [(i * [0] + (4 - i) * [1.24]) for i in range(5)]
        >>> for x in X: print(x)
        [1.24, 1.24, 1.24, 1.24]
        [0, 1.24, 1.24, 1.24]
        [0, 0, 1.24, 1.24]
        [0, 0, 0, 1.24]
        [0, 0, 0, 0]
        >>> ' '.join(['{0:.3}'.format(f(x)) for x in X])  # [np.round(f(x), 3) for x in X]
        '0.091 0.186 0.336 0.456 0.0'

        One needs to solve a trinary deceptive function where f-value (to
        be minimized) is monotonuously decreasing with increasing distance
        to the global optimum >= 1. That is, the global optimum is
        surrounded by 3^n - 1 local optima that have the better values the
        further they are away from the global optimum.

        Conclusion: it is a rather suspicious sign if an algorithm finds the global
        optimum of this function in larger dimension.

        See also http://benchmarkfcns.xyz/benchmarkfcns/xinsheyangn2fcn.html
    """
        x = np.asarray(x)
        val = np.sum(np.abs(x)) * np.exp(-np.sum(np.sin(np.square(x))))  # np.mean under the exponential makes the function much easier
        if termination_friendly and val < 1:
            val **= 1. / len(x)
        return val

    @staticmethod
    def binval(x, foffset=None):
        """return ``sum_i(0 if (optimum[0] <= x[i] <= optimum[1]) else 2**i)``

        to be minimized and add `binary_foffset` at the optimum.

        Details: the result is computed as `int`, because in dimension > 54
        a `float` representation can not account for the least sensitive
        bit anymore. Because we minimize, this is not necessarily a big
        problem.
        """
        optimum = binary_optimum_interval
        s = sum_(0 if optimum[0] <= val <= optimum[1] else 2**i
                 for i, val in enumerate(x))
        return s if s else binary_foffset if foffset is None else foffset
    @staticmethod
    def leadingones(x, foffset=None):
        """return ``len(x) - nb of leading-ones-in-x`` to be minimized,

        where only values in [optimum[0], optimum[1]] are considered to be
        "equal to" 1 and add `binary_foffset` at the optimum.

        """
        optimum = binary_optimum_interval
        s = len(x)  # worst value
        for xi in x:
            if optimum[0] <= xi <= optimum[1]:
                s -= 1
            else:
                break
        return s if s else binary_foffset if foffset is None else foffset
    @staticmethod
    def onemax(x, foffset=None):
        """return ``sum_i(0 if (optimum[0] <= x[i] <= optimum[1]) else 1)``

        to be minimized and add `binary_foffset` at the optimum.
        """
        optimum = binary_optimum_interval
        s = sum_(0 if optimum[0] <= val <= optimum[1] else 1 for val in x)
        return s if s else binary_foffset if foffset is None else foffset

binary_optimum_interval = (0.5, 1.5)
'''default interval where the optimum is assumed on binary functions.

    The interval is chosen such that the value from round(.) or floor(.
    + 1/2) or int(. + 1/2) is in the interval middle. This prevents
    some unexpected outcomes with algorithms that search on the
    continuous values. The most logical domain boundary values are now
    between [-0.499, 1.499] and [0, 1].
    '''
binary_foffset = (1e-3 - 1e-4) * 0
'''default f-offset for binary functions at the optimum.
    '''

class _coco_F0(object):
    """return a "normalized" BBOB function, funID=1..24 when suite='bbob'.

    The `fun` attribute is the original function which also provides the
    `fun.final_target_hit` attribute. The `suite` attribute contains all
    nonnormalized problems from the standard full suite with the given
    `funID` and 15 instances with numbers ``>= instance``.

    `self.x_add` is the additional x-offset and can be set to zero to recover
    the orginal x-offset and optimum.
    """
    def __init__(self, funID, dimension=10, suite='bbob', instance=1):
        """initialize or re-initialize ``self``"""
        self._input_parameters = dict(l for l in list(locals().items())
                                      if l[0] != 'self')  # for the record
        import cocoex
        if suite not in cocoex.known_suite_names:
            raise ValueError("Sorry, suite '{0}' is not known, choices are {1}"
                             .format(suite, cocoex.known_suite_names))
        self.suite = cocoex.Suite(suite,  # caveat: unknown suite may crash Python
                        'instances: {0}-{1}'.format(instance, instance + 14),
                        'function_indices: ' + str(funID))
        self.fun = self.suite.get_problem_by_function_dimension_instance(
            funID, dimension, instance)
        self.set_opt()
        self.fun = self.suite.get_problem_by_function_dimension_instance(
            funID, dimension, instance)  # reset final_target_hit
    def __getattr__(self, name):
        if name == '_best_parameter':
            raise AttributeError("_coco_F0 has not attribute _best_parameter")
        return getattr(self.fun, name)
    def set_opt(self):
        self.fun._best_parameter('print')
        self.x_opt = np.loadtxt('._bbob_problem_best_parameter.txt')
        self.x_add = self.x_opt
        self.f_opt = self.fun(self.x_opt)
        self.f_add = -self.f_opt
    def __call__(self, x):
        return self.fun(self.x_add + x) + self.f_add
    def constraint(self, x):
        return self.fun.constraint(self.x_add + x)
    @property
    def lower_bounds(self):
        return self.fun.lower_bounds - self.x_add
    @property
    def upper_bounds(self):
        return self.fun.upper_bounds - self.x_add
    @property
    def initial_solution(self):
        return self.fun.initial_solution - self.x_add
    def initial_solution_proposal(self, restart_number=None):
        return self.fun.initial_solution_proposal(restart_number) - self.x_add
    @property
    def final_target_hit(self):
        return self.fun.final_target_hit
_coco_F_0 = _coco_F0  # for backwards compatibility

ff = FitnessFunctions()
