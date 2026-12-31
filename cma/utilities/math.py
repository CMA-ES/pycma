# -*- coding: utf-8 -*-
""" various math utilities, notably `eig` and a collection of simple
functions in `Mh`
"""
from __future__ import absolute_import, division, print_function  #, unicode_literals
# from future.builtins.disabled import *  # don't use any function which could lead to different results in Python 2 vs 3
import warnings as _warnings
import numpy as np
from .python3for2 import range
del absolute_import, division, print_function  #, unicode_literals

def ifloat(float_):
    """remove np type of a number, return `int` or `float`.

    Return the unchanged argument iff ``isinstance(float_, int)``.

    Remark that `np.float64` is an instance of `float` however `np.int64`
    is not an instance if `int` (for good reasons). That is,
    ``isinstance(np.array([1])[0], int) is False`` while
    ``isinstance(np.array([1.])[0], float) is True``, as of numpy 2.x in 2025.
    """
    return float_ if isinstance(float_, int) else float(float_)
    # isinstance(float_, (int, float)) is not faster, but also,
    # isinstance(np.float, float) is sometimes(!) True

def lifloat(li, maxlen=100):
    """make print([np.float64(3.3)]) look nicer"""
    if (isinstance(li, list) and len(li) <= maxlen and
            not isinstance(li[0], int) and float(li[0]) is not li[0]):
        return [ifloat(i) for i in li]
    return li

def _sqrt_len(x):  # makes randhss option pickable
    return len(x)**0.5

def randhss(n, dim, norm_=_sqrt_len, randn=np.random.randn):
    """`n` iid `dim`-dimensional vectors with length ``norm_(vector)``.

    The vectors are uniformly distributed on a hypersphere surface.

    CMA-ES diverges with popsize 100 in 15-D without option
    'CSA_clip_length_value': [0,0].

    >>> from cma.utilities.math import randhss
    >>> dim = 3
    >>> assert dim - 1e-7 < sum(randhss(1, dim)[0]**2) < dim + 1e-7

    """
    arv = randn(n, dim)
    for v in arv:
        v *= norm_(v) / np.sum(v**2)**0.5
    return arv

def randhss_mixin(n, dim, norm_=_sqrt_len,
                  c=lambda d: 1. / d, randn=np.random.randn):
    """`n` iid vectors uniformly distributed on the hypersphere surface with
    mixing in of normal distribution, which can be beneficial in smaller
    dimension.
    """
    arv = randhss(n, dim, norm_, randn)
    c = min((1, c(dim)))
    if c > 0:
        if c > 1:  # can never happen
            raise ValueError("c(dim)=%f should be <=1" % c)
        for v in arv:
            v *= (1 - c**2)**0.5 # has 2 / c longer time horizon than 1 - c
            v += c * randn(1, dim)[0]  # c is sqrt(2/c) times smaller than sqrt(c * (2 - c))
    return arv

def to_correlation_matrix(c):
    """Normalize C in place and return its symmetrized correlation matrix.

    >>> import numpy as np
    >>> from cma.utilities.math import to_correlation_matrix
    >>> c = np.array([[4., 3.], [3., 9.]])
    >>> result = to_correlation_matrix(c)
    >>> np.allclose(result, [[1., 0.5], [0.5, 1.]])
    True
    >>> np.allclose(c, result)
    True

    Copy the diagonal before modifying C: ``np.diag`` can return a view.

    >>> c = np.array([[4., 6.], [0., 9.]])
    >>> result = to_correlation_matrix(c)
    >>> np.allclose(c, [[1., 1.], [0., 1.]])
    True
    >>> np.allclose(result, [[1., 0.5], [0.5, 1.]])
    True

    """
    std = np.sqrt(np.diag(c))
    c /= std[:, None]
    c /= std[None, :]
    c = (c + c.T) / 2.0
    assert np.allclose(np.diag(c), 1)
    return c

_warnings.filterwarnings(  # one message for each value (which is given in the message)
    'once', message="using exponential smoothing with .* rolling average")
def moving_average(x, w=7):
    """rolling average without biasing boundary effects.

    The first entries give the average over all first
    values (until the window width is reached).

    If `w` is not an integer, expontential smoothing with weights
    proportionate to ``(1 - 1/w)**i`` summing to one is executed, thereby
    putting about 1 - exp(-1) ≈ 0.63 of the weight sum on the last `w`
    entries.

    Details: the average is mainly based on `np.convolve`, whereas
    exponential smoothing is for the time being numerically inefficient and
    scales quadratically with the length of `x`.
"""
    if w == 1:
        return x
    elif isinstance(w, int):  # interpret as window width
        w = min((w, len(x)))  # window width
        return np.hstack([[np.mean(x[:i]) for i in range(1, w)],
                          np.convolve(x, w * [1 / w], mode='valid')])
    else:  # exponential smoothing
        if w == int(w):
            _warnings.warn("using exponential smoothing with time"
                           " horizon {0}. \nUse `int` type to get the"
                           " rolling average.".format(w))
        v = 1 - 1 / w
        return np.asarray([sum([v**j * x[i-j] for j in range(i + 1)])
                             / sum([v**j for j in range(i + 1)])
                           for i in range(len(x))])

def Hessian(f, x0, eps=1e-6):
    """Hessian estimate for `f` at `x0`"""
    if eps is None:
        eps = 1e-6  # restore default
    x0 = np.asarray(x0)
    e = np.eye(len(x0))
    H = 0 * e
    for i in range(len(x0)):
        ei = eps * e[i]
        for j in range(i+1):
            ej = eps * e[j]
            H[i,j] = (f(x0 + ei + ej) - f(x0 + ei) - f(x0 + ej) + f(x0)) / eps**2
            H[j, i] = H[i, j]
    return H

def geometric_sd(vals, **kwargs):
    """return geometric standard deviation of `vals`.

    The gsd is invariant under linear scaling and independent
    of the choice of the log-exp base.

    ``kwargs`` are passed to `np.std`, in particular `ddof`.
    """
    return np.exp(np.std(np.log(vals), **kwargs))

def normal_ppf(p):
    """return an approximation of the inverse cdf value of a standard normal distribution,

    assuming 0 < p <= 1/2. This is the "sigma" for which the tail
    distribution has probability `p` (AKA quantile or percentile point
    function).

    For ``p=1/2`` we have ``sigma = 0``. The approximation ``0.79 + 1.49 x
    sqrt(-log(p)) + alpha x sqrt(p)``, where alpha=0.637... is such that
    p=1/2 maps to sigma=0, has a sigma error within [-0.02, 0.029] for ``p
    >= 1e-12`` and for ``p >= 1e-22`` with an additional correction as
    applied. The error is less than 0.0121 for all p <= 0.1. The relative
    sigma error for p->1/2 and hence sigma->0 is < 0.11.

    The input `p` may be an `np.array`.

    The following is the Python code to assess the accuracy::

        %pylab
        import scipy
        from scipy import stats
        import cma

        normal_ppf = cma.utilities.math.normal_ppf

        pp = np.logspace(-15, np.log10(0.5), 5400)  # target tail probabilities

        if 1 < 3:  # sigma vs p
            figure(53)
            gcf().clear()
            grid(True, which='both')
            xlabel('tail probability')
            ylabel('sigma')
            semilogx(pp, normal_ppf(pp), label='approximation')
            semilogx(pp, scipy.stats.norm.ppf(pp), label='true')
            legend()
            # semilogx(pp, -sqrt(7 * log(1/pp/4 + pp)) / 2)
            # semilogx(pp, -scipy.stats.norm.ppf(pp/2))
            # semilogx(pp, sqrt(7 * log((1/pp + pp) / 2)) / 2)
        if 1 < 3:  # Delta sigma vs p
            figure(54)
            gcf().clear()
            grid(True, which='both')
            xlabel('tail probability')
            ylabel('sigma difference (error)')
            semilogx(pp, normal_ppf(pp) - scipy.stats.norm.ppf(pp),
                    label='absolute')
            abs_error = max(np.abs(normal_ppf(pp) - scipy.stats.norm.ppf(pp)))
            semilogx(pp, (normal_ppf(pp) - scipy.stats.norm.ppf(pp)) / np.maximum(1e-12, -scipy.stats.norm.ppf(pp)),
                    label='relative')
            rel_error = max((normal_ppf(pp) - scipy.stats.norm.ppf(pp))
                              / np.maximum(1e-12, -scipy.stats.norm.ppf(pp)))
            ylim(-max(np.abs(ylim())), max(np.abs(ylim())))
            text(xlim()[0], ylim()[0] * 0.98,
                ' the largest absolute and relative errors are {} and {}'
                .format(np.round(abs_error, 6), np.round(rel_error, 6)))
            legend()
        if 11 < 3:
            figure(55)
            gcf().clear()
            grid(True, which='both')
            xlabel('tail probability')
            ylabel('sigma ratio')
            semilogx(pp, normal_ppf(pp) / scipy.stats.norm.ppf(pp))
        if 11 < 3:
            figure(56)
            gcf().clear()
            ylabel('probability ratio')
            xlabel('sigma')
            plot(stats.norm.ppf(pp), stats.norm.cdf(normal_ppf(pp)) / pp)
            grid(True, which='both')
        if 1 < 3:  # true p of sigma vs p input
            figure(56)
            gcf().clear()
            ylabel('true probability ratio')
            xlabel('tail probability (input)')
            semilogx(pp, pp / stats.norm.cdf(normal_ppf(pp)))
            grid(True, which='both')

    The approximation is by construction exact for p=1/2. For small
    probabilities (sigma < -7), the probability is quite sensitive: roughly
    speaking, a Delta sigma of 0.05 / 0.25 / 1 changes the probability by a
    factor of 1.4 / 3 / 50, respectively.
    """
    if np.any(p > 1/2) or np.any(p <= 0):
        raise ValueError("0 < p <= 1/2 is required but p was {0}".format(p))
    def val(p):
        """a sigma approximation with an error in ]-0.013, 0.008[ for 1e-12 <= p <= 1e-4 where sigma < -3.5
        """
        return 0.79 - 1.49 * np.sqrt(-np.log(p))
        # return 0.7 - 1.47 * np.sqrt(-np.log(p))
        # return 0.825 - 1.5 * np.sqrt(-np.log(p))

    # correction for p > 1e-4 which is by construction exact for p = 1/2:
    fac = - val(1/2) / (1/2)**0.5  # == 0.6371122192733119
    return val(p * np.maximum(1, -np.log(p) / 29)  # increase for small p while staying below the true sigma
              ) + fac * p**0.5  # add correction for 1e-5 < p <= 1/2
    # was (worse):
    # return -np.sqrt(1.75 * np.log(
    #             np.maximum(1, -np.log(p) / 9)   # correction for sigma < -3.66
    #             * np.maximum(1, -np.log(p) / 14.5)  # correction for sigma < -4.9
    #             / p / 4 + p))

def testchisquare(nsucc1, n1, nsucc2, n2=None, **kwargs):
    """test (success) frequency nsucc1 of n1 against nsucc2 of n2.

    By default, ``n2 = n1``, hence `n2` can be omitted in this case. The
    frequency data ``nsucc1, n1, nsucc2, n2`` and the `kwargs` are passed to
    `scipy.stats.contingency.chi2_contingency` for a chi-square test of
    independence.

    Return the probability that both success "frequencies" stem from the same
    underlying distribution (H0). More specifically, return the probability
    (upper bound) to observe the given or a greater discrepancy between the two
    success frequency data, given the data stem from the same distribution
    (formally, are independent of the "row" index (1, 2), hence "test of
    independence").

    Example: when testing 3 versus 8 successes observed in 25 trials
    respectively, we find that p = 0.17 = 17% or about 1/6 under H0::

        import cma
        cma.utilities.math.testchisquare(3, 25, 8)

        0.17207161769462614

    Details: testing the successes ``nsucc1, nsucc2`` is equivalent to testing the
    respective failures ``n1 - nsucc1, n2 - nsucc2``.

    With ``n1 = n2 = 15``, we test ``nsucc1 = [0, 1, ...]`` against several ``nsucc2``::

        import cma
        t = cma.utilities.math.testchisquare  # scipy needs to be installed

        n = 15
        print('nsucc   nfail   p')
        for p1 in range(6):
            for delta in [4, 5, 6]:
                p2 = p1 + (p1 > 1) + delta
                print(' {} {} (= {} {}) {:.2}'.format(
                        p1, p2, n-p1, n-p2, t(p1, n, p2)))
            print(' ')

        nsucc   nfail   p
         0 4 (= 15 11) 0.11
         0 5 (= 15 10) 0.05
         0 6 (= 15 9) 0.022
         
         1 5 (= 14 10) 0.17
         1 6 (= 14 9) 0.084
         1 7 (= 14 8) 0.039
         
         2 7 (= 13 8) 0.11
         2 8 (= 13 7) 0.053
         2 9 (= 13 6) 0.023
         
         3 8 (= 12 7) 0.13
         3 9 (= 12 6) 0.062
         3 10 (= 12 5) 0.027
         
         4 9 (= 11 6) 0.14
         4 10 (= 11 5) 0.067
         4 11 (= 11 4) 0.028
         
         5 10 (= 10 5) 0.14
         5 11 (= 10 4) 0.067
         5 12 (= 10 3) 0.027

    Testing 1 (of n=15) versus 6 yields p=0.084 (4-th row), testing 1 versus 7
    yields p=0.039. The shown p-values are monotonuously increasing(!) with
    increasing n: with n = 7, the mentioned p-values are smaller (about 0.033
    and 0.007, respectively), with ``n -> infinity`` they reach about 0.13 and
    0.077, respectively.

    Remark: under H0, p~U[0,1], hence E ln(p) = -1 and the geometric average p
    equals 1/e.
"""
# s1, s2, n = 0, 5, 15  # tests comparing code:
# (float(st.fisher_exact([[s1, s2], [n-s1, n-s2]]).pvalue), 
#  cma.s.testchisquare(s1, n, s2),
#  float(st.boschloo_exact([[s1, s2], [n-s1, n-s2]]).pvalue))
    try:
        import scipy.stats
    except ImportError:
        _warnings.warn("Please 'pip install scipy' to run the statistical test")
        return
    if n1 <= 0:
        raise ValueError("n1={0} must be >= 1".format(n1))  # noqa: UP030, UP032
    if n2 is None:
        n2 = n1
    elif n2 <= 0:
        raise ValueError("n2={0} must be >= 1".format(n2))  # noqa: UP030, UP032
    if nsucc1 < 0 or nsucc2 < 0:
        raise ValueError("nsucc1={0} and nsucc2={1} must both be >= 0"  # noqa: UP030, UP032
                         .format(nsucc1, nsucc2))
    if nsucc1 == nsucc2 == 0 or (nsucc1 == n1 and nsucc2 == n2):
        return 1.0  # gives an error when calling chi2_contingency
    return float(scipy.stats.contingency.chi2_contingency(
                        [[nsucc1, n1 - nsucc1], [nsucc2, n2 - nsucc2]],
                        **kwargs).pvalue)

_testranksum_method_exact_threshold = 55000
def testranksum(data1, data2, **kwargs):
    """return p-value computed with `mannwhitneyu` from `scipy.stats`.

    ``testranksum(data1, data2)`` returns the probability that `data1` and
    `data2`, or more discrepant data, are generated while P(d1 < d2) = P(d1 >
    d2) = 1/2 is true (AKA H0).

    This function calls `scipy.stats.mannwhitneyu` passing data and `kwargs`,
    setting by default ``alternative='two-sided'`` and ``method='exact' if
    len(data1) * len(data2) < 55000 else 'auto'``. Pass ``method='auto'`` when
    execution speed is an issue.

    When given ``paired=True``, make a sign test by counting the signs of the
    pairwise differences and use `scipy.stats.binomtest`. Equality is counted as
    1/2. When the number of equalities is odd, one count is dropped. In contrast
    to the Wilcoxon signed-rank test, this test does not require a symmetric
    distribution of differences.

    The minimal data sizes to possibly get p < 1% two-sided are::

        import cma
        ranksum = cma.utilities.math.testranksum
        [(n, 1e-4 * int(0.5 + 1e4 *  # round and remove np type
             ranksum(range(n[0]), range(n[0], n[0] + n[1]))))
                for n in [[5, 5], [4, 6], [3, 9], [2, 19], [1, 200]]]
        # n1, n2, p-value
        [([5, 5], 0.0079),
         ([4, 6], 0.0095),
         ([3, 9], 0.0091),
         ([2, 19], 0.0095),
         ([1, 200], 0.01)]

    The probabilities are exactly doubled with ``'alterative='less'`` passed as
    argument.

    The paired test with ``2 x n`` data has a minimal two-sided p-value of ``2 /
    2^n`` and can be more than ten times smaller than the unpaired test when
    ``n >= 5``::

        import cma

        print('            p-value')
        print('2 x n  unpaired  paired')
        for n in [4, 5, 6, 8]:
            a = list(range(n))
            b = [ai + 0.5 for ai in a]
            print('{0} + {0}'.format(n), end='')
            for paired in [False, True]:
                print('   {0:.4f}'.format(cma.s.testranksum(a, b, paired=paired)), end='')
            print()

                    p-value
        2 x n  unpaired  paired
        4 + 4   0.6857   0.1250
        5 + 5   0.6905   0.0625
        6 + 6   0.6991   0.0312
        8 + 8   0.7209   0.0078
  
    Hence, the minimal data size for this paired p-value to possibly become
    smaller than 5% or 1% is 6 or 8, respectively. The minimal unpaired p-value
    (under full data separation, above code with ``b = [ai + 10 for ai in a]``)
    is in these cases::

                    p-value
        2 x n  unpaired  paired
        4 + 4   0.0286   0.1250
        5 + 5   0.0079   0.0625
        6 + 6   0.0022   0.0312
        8 + 8   0.0002   0.0078    
    
    Details: the above threshold for ``method='exact'`` can be changed by
    assigning `cma.utilities.math._testranksum_method_exact_threshold`.

    Remark: under H0, p~U[0,1], hence E ln(p) = -1 and the geometric average p
    equals 1/e.
"""
    try:
        import scipy.stats
    except ImportError:
        _warnings.warn("Please 'pip install scipy' to run the statistical test")
        return
    if kwargs.pop('paired', False):
        if len(data1) != len(data2):
            raise ValueError('``testranksum(data1, data2, paired=True)`` requires'
                             ' ``len(data1) == len(data2)``, '
                             '\nhowever lengths were {0} and {1}'
                             .format(len(data1), len(data2)))
        d = np.asarray(data1) - data2  # like wilcoxon
        n = len(d)
        n0 = sum(d == 0)
        n1 = sum(d > 0) + int(n0 / 2)
        if n0 % 2:  # n0 is odd
            n -= 1
        return float(scipy.stats.binomtest(n1, n, **kwargs).pvalue)
    exact = len(data1) * len(data2) < _testranksum_method_exact_threshold
    kwargs.setdefault('method', 'exact' if exact else 'auto')
    kwargs.setdefault('alternative', 'two-sided')
    return float(scipy.stats.mannwhitneyu(data1, data2, **kwargs).pvalue)

class UpdatingAverage(object):
    """use instead of a `list` when too many values must be averaged"""
    def __init__(self):
        self.count = 0
        self.sum = 0
    def append(self, val):
        self(val)
    def __call__(self, val):
        """add a value to compute the average"""
        self.sum += val
        self.count += 1
    @property
    def value(self):
        """current average value"""
        return self.sum / self.count


# Symmetric Householder reduction to tridiagonal form, translated from JAMA package.
def eig(C):
    """eigendecomposition of a symmetric matrix, much slower than
    `numpy.linalg.eigh`, return ``(EVals, Basis)``, the eigenvalues
    and an orthonormal basis of the corresponding eigenvectors, where

        ``Basis[i]``
            the i-th row of ``Basis``
        columns of ``Basis``, ``[Basis[j][i] for j in range(len(Basis))]``
            the i-th eigenvector with eigenvalue ``EVals[i]``

    """

# class eig(object):
#     def __call__(self, C):

# Householder transformation of a symmetric matrix V into tridiagonal form.
    # -> n             : dimension
    # -> V             : symmetric nxn-matrix
    # <- V             : orthogonal transformation matrix:
    #                    tridiag matrix == V * V_in * V^t
    # <- d             : diagonal
    # <- e[0..n-1]     : off diagonal (elements 1..n-1)

    # Symmetric tridiagonal QL algorithm, iterative
    # Computes the eigensystem from a tridiagonal matrix in roughtly 3N^3 operations
    # -> n     : Dimension.
    # -> d     : Diagonale of tridiagonal matrix.
    # -> e[1..n-1] : off-diagonal, output from Householder
    # -> V     : matrix output von Householder
    # <- d     : eigenvalues
    # <- e     : garbage?
    # <- V     : basis of eigenvectors, according to d


    #  tred2(N, B, diagD, offdiag); B=C on input
    #  tql2(N, diagD, offdiag, B);

    #  private void tred2 (int n, double V[][], double d[], double e[]) {
    def tred2 (n, V, d, e):
        #  This is derived from the Algol procedures tred2 by
        #  Bowdler, Martin, Reinsch, and Wilkinson, Handbook for
        #  Auto. Comp., Vol.ii-Linear Algebra, and the corresponding
        #  Fortran subroutine in EISPACK.

        num_opt = False  # factor 1.5 in 30-D

        for j in range(n):
            d[j] = V[n - 1][j]  # d is output argument

        # Householder reduction to tridiagonal form.

        for i in range(n - 1, 0, -1):
            # Scale to avoid under/overflow.
            h = 0.0
            if not num_opt:
                scale = 0.0
                for k in range(i):
                    scale = scale + abs(d[k])
            else:
                scale = sum(abs(d[0:i]))

            if scale == 0.0:
                e[i] = d[i - 1]
                for j in range(i):
                    d[j] = V[i - 1][j]
                    V[i][j] = 0.0
                    V[j][i] = 0.0
            else:

                # Generate Householder vector.
                if not num_opt:
                    for k in range(i):
                        d[k] /= scale
                        h += d[k] * d[k]
                else:
                    d[:i] /= scale
                    h = np.dot(d[:i], d[:i])

                f = d[i - 1]
                g = h**0.5

                if f > 0:
                    g = -g

                e[i] = scale * g
                h = h - f * g
                d[i - 1] = f - g
                if not num_opt:
                    for j in range(i):
                        e[j] = 0.0
                else:
                    e[:i] = 0.0

                # Apply similarity transformation to remaining columns.

                for j in range(i):
                    f = d[j]
                    V[j][i] = f
                    g = e[j] + V[j][j] * f
                    if not num_opt:
                        for k in range(j + 1, i):
                            g += V[k][j] * d[k]
                            e[k] += V[k][j] * f
                        e[j] = g
                    else:
                        e[j + 1:i] += V.T[j][j + 1:i] * f
                        e[j] = g + np.dot(V.T[j][j + 1:i], d[j + 1:i])

                f = 0.0
                if not num_opt:
                    for j in range(i):
                        e[j] /= h
                        f += e[j] * d[j]
                else:
                    e[:i] /= h
                    f += np.dot(e[:i], d[:i])

                hh = f / (h + h)
                if not num_opt:
                    for j in range(i):
                        e[j] -= hh * d[j]
                else:
                    e[:i] -= hh * d[:i]

                for j in range(i):
                    f = d[j]
                    g = e[j]
                    if not num_opt:
                        for k in range(j, i):
                            V[k][j] -= (f * e[k] + g * d[k])
                    else:
                        V.T[j][j:i] -= (f * e[j:i] + g * d[j:i])

                    d[j] = V[i - 1][j]
                    V[i][j] = 0.0

            d[i] = h
        # end for i--

        # Accumulate transformations.

        for i in range(n - 1):
            V[n - 1][i] = V[i][i]
            V[i][i] = 1.0
            h = d[i + 1]
            if h != 0.0:
                if not num_opt:
                    for k in range(i + 1):
                        d[k] = V[k][i + 1] / h
                else:
                    d[:i + 1] = V.T[i + 1][:i + 1] / h

                for j in range(i + 1):
                    if not num_opt:
                        g = 0.0
                        for k in range(i + 1):
                            g += V[k][i + 1] * V[k][j]
                        for k in range(i + 1):
                            V[k][j] -= g * d[k]
                    else:
                        g = np.dot(V.T[i + 1][0:i + 1], V.T[j][0:i + 1])
                        V.T[j][:i + 1] -= g * d[:i + 1]

            if not num_opt:
                for k in range(i + 1):
                    V[k][i + 1] = 0.0
            else:
                V.T[i + 1][:i + 1] = 0.0


        if not num_opt:
            for j in range(n):
                d[j] = V[n - 1][j]
                V[n - 1][j] = 0.0
        else:
            d[:n] = V[n - 1][:n]
            V[n - 1][:n] = 0.0

        V[n - 1][n - 1] = 1.0
        e[0] = 0.0


    # Symmetric tridiagonal QL algorithm, taken from JAMA package.
    # private void tql2 (int n, double d[], double e[], double V[][]) {
    # needs roughly 3N^3 operations
    def tql2 (n, d, e, V):

        #  This is derived from the Algol procedures tql2, by
        #  Bowdler, Martin, Reinsch, and Wilkinson, Handbook for
        #  Auto. Comp., Vol.ii-Linear Algebra, and the corresponding
        #  Fortran subroutine in EISPACK.

        num_opt = False  # using vectors from numpy makes it faster

        if not num_opt:
            for i in range(1, n):  # (int i = 1; i < n; i++):
                e[i - 1] = e[i]
        else:
            e[0:n - 1] = e[1:n]
        e[n - 1] = 0.0

        f = 0.0
        tst1 = 0.0
        eps = 2.0**-52.0
        for l in range(n):  # (int l = 0; l < n; l++) {

            # Find small subdiagonal element

            tst1 = max(tst1, abs(d[l]) + abs(e[l]))
            m = l
            while m < n:
                if abs(e[m]) <= eps * tst1:
                    break
                m += 1

            # If m == l, d[l] is an eigenvalue,
            # otherwise, iterate.

            if m > l:
                iiter = 0
                while 1:  # do {
                    iiter += 1  # (Could check iteration count here.)

                    # Compute implicit shift

                    g = d[l]
                    p = (d[l + 1] - g) / (2.0 * e[l])
                    r = (p**2 + 1)**0.5  # hypot(p,1.0)
                    if p < 0:
                        r = -r

                    d[l] = e[l] / (p + r)
                    d[l + 1] = e[l] * (p + r)
                    dl1 = d[l + 1]
                    h = g - d[l]
                    if not num_opt:
                        for i in range(l + 2, n):
                            d[i] -= h
                    else:
                        d[l + 2:n] -= h

                    f = f + h

                    # Implicit QL transformation.

                    p = d[m]
                    c = 1.0
                    c2 = c
                    c3 = c
                    el1 = e[l + 1]
                    s = 0.0
                    s2 = 0.0

                    # hh = V.T[0].copy()  # only with num_opt
                    for i in range(m - 1, l - 1, -1):  # (int i = m-1; i >= l; i--) {
                        c3 = c2
                        c2 = c
                        s2 = s
                        g = c * e[i]
                        h = c * p
                        r = (p**2 + e[i]**2)**0.5  # hypot(p,e[i])
                        e[i + 1] = s * r
                        s = e[i] / r
                        c = p / r
                        p = c * d[i] - s * g
                        d[i + 1] = h + s * (c * g + s * d[i])

                        # Accumulate transformation.

                        if not num_opt:  # overall factor 3 in 30-D
                            for k in range(n):  # (int k = 0; k < n; k++) {
                                h = V[k][i + 1]
                                V[k][i + 1] = s * V[k][i] + c * h
                                V[k][i] = c * V[k][i] - s * h
                        else:  # about 20% faster in 10-D
                            hh = V.T[i + 1].copy()
                            # hh[:] = V.T[i+1][:]
                            V.T[i + 1] = s * V.T[i] + c * hh
                            V.T[i] = c * V.T[i] - s * hh
                            # V.T[i] *= c
                            # V.T[i] -= s * hh

                    p = -s * s2 * c3 * el1 * e[l] / dl1
                    e[l] = s * p
                    d[l] = c * p

                    # Check for convergence.
                    if abs(e[l]) <= eps * tst1:
                        break
                # } while (Math.abs(e[l]) > eps*tst1);

            d[l] = d[l] + f
            e[l] = 0.0


        # Sort eigenvalues and corresponding vectors.
        if 11 < 3:
            for i in range(n - 1):  # (int i = 0; i < n-1; i++) {
                k = i
                p = d[i]
                for j in range(i + 1, n):  # (int j = i+1; j < n; j++) {
                    if d[j] < p:  # NH find smallest k>i
                        k = j
                        p = d[j]

                if k != i:
                    d[k] = d[i]  # swap k and i
                    d[i] = p
                    for j in range(n):  # (int j = 0; j < n; j++) {
                        p = V[j][i]
                        V[j][i] = V[j][k]
                        V[j][k] = p
    # tql2

    N = len(C[0])
    if 11 < 3:
        V = np.array([x[:] for x in C])  # copy each "row"
        N = V[0].size
        d = np.zeros(N)
        e = np.zeros(N)
    else:
        V = [[x[i] for i in range(N)] for x in C]  # copy each "row"
        d = N * [0.]
        e = N * [0.]

    tred2(N, V, d, e)
    tql2(N, d, e, V)
    return np.array(d), np.array(V)

class MathHelperFunctions(object):
    """static convenience math helper functions, if the function name
    is preceded with an "a", a numpy array is returned

    TODO: there is probably no good reason why this should be a class and not a
    module.

    """
    @staticmethod
    def aclamp(x, upper):
        return -MathHelperFunctions.apos(-x, -upper)
    @staticmethod
    def equals_approximately(a, b, eps=1e-12):
        if a < 0:
            a, b = -1 * a, -1 * b
        return (a - eps < b < a + eps) or ((1 - eps) * a < b < (1 + eps) * a)
    @staticmethod
    def vequals_approximately(a, b, eps=1e-12):
        a, b = np.array(a), np.array(b)
        idx = np.nonzero(a < 0)[0]  # find
        if len(idx):
            a[idx], b[idx] = -1 * a[idx], -1 * b[idx]
        return bool((np.all(a - eps < b) and np.all(b < a + eps))  # avoid np.bool_
                    or (np.all((1 - eps) * a < b) and np.all(b < (1 + eps) * a)))
    @staticmethod
    def expms(A, eig=np.linalg.eigh):
        """matrix exponential for a symmetric matrix"""
        # TODO: check that this works reliably for low rank matrices
        # first: symmetrize A
        D, B = eig(A)
        return np.dot(B, (np.exp(D) * B).T)
    @staticmethod
    def amax(vec, vec_or_scalar):
        return np.array(MathHelperFunctions.max(vec, vec_or_scalar))
    @staticmethod
    def max(vec, vec_or_scalar):
        b = vec_or_scalar
        if np.isscalar(b):
            m = [max(x, b) for x in vec]
        else:
            m = [max(vec[i], b[i]) for i in range(len((vec)))]
        return m
    @staticmethod
    def minmax(val, min_val, max_val):
        assert min_val <= max_val
        return min_val if val < min_val else max_val if val > max_val else val
        # return min((max_val, max((val, min_val))))  # somewhat slower
    @staticmethod
    def aminmax(val, min_val, max_val):
        return np.array([min((max_val, max((v, min_val)))) for v in val])
    @staticmethod
    def amin(vec_or_scalar, vec_or_scalar2):
        return np.array(MathHelperFunctions.min(vec_or_scalar, vec_or_scalar2))
    @staticmethod
    def min(a, b):
        iss = np.isscalar
        if iss(a) and iss(b):
            return min(a, b)
        if iss(a):
            a, b = b, a
        # now only b can be still a scalar
        if iss(b):
            return [min(x, b) for x in a]
        else:  # two non-scalars must have the same length
            return [min(a[i], b[i]) for i in range(len((a)))]
    @staticmethod
    def norm(vec, expo=2):
        return sum(vec**expo)**(1 / expo)
    @staticmethod
    def apos(x, lower=0):
        """clips argument (scalar or array) from below at lower"""
        if lower == 0:
            return (x > 0) * x
        else:
            return lower + (x > lower) * (x - lower)

    @staticmethod
    def apenalty_quadlin(x, lower=0, upper=None):
        """Huber-like smooth penality which starts at lower.

        The penalty is zero below lower and affine linear above upper.

        Return::

            0, if x <= lower
            quadratic in x, if lower <= x <= upper
            affine linear in x with slope upper - lower, if x >= upper

        `upper` defaults to ``lower + 1``.

        """
        if upper is None:
            upper = np.asarray(lower) + 1
        z = np.asarray(x) - lower
        del x  # assert that x is not used anymore accidentally
        u = np.asarray(upper) - lower
        return (z > 0) * ((z <= u) * (z ** 2 / 2) + (z > u) * u * (z - u / 2))
    @staticmethod
    def huber2(x, delta, eps=0):
        """y-shifted Huber function, return huber(x, delta) + delta/2 + eps.

        `huber2` maps `x` to ``abs(x) + eps`` if ``abs(x) >= delta`` and
        otherwise to a quadratic law of `x` mapping 0 to ``delta/2 + eps``
        which makes the first derivative of `huber2` continuous.

        Details: `x` may be scalar or a `numpy` array. Setting eps =
        -delta/2 recovers the Huber loss.

        >>> import numpy as np
        >>> import cma
        >>> hus = cma.utilities.math.Mh.huber2(np.asarray([
        ...     -1, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2]), 0.5)
        >>> ' '.join(['{0:.2}'.format(n) for n in hus])
        '1.0 0.8 0.6 0.41 0.29 0.25 0.29 0.41 0.6 0.8 1.0 1.2 1.4 1.6 1.8 2.0'

    """
        x2 = np.square(x)
        return ((x2 < delta**2) * (delta / 2 + x2 / (2 * delta)) +
                (x2 >= delta**2) * np.abs(x) + eps)

    _chiN_dict = {1: 0.7978845608028654, 2: 1.2533141373156,
                  3: 1.59576912160573,   4: 1.87997120597325,
                  5: 2.1276921621409746, 6: 2.3499640074665633}
    _chiN_dict = dict(enumerate([0.0, 0.7978845608028655, 1.2533141373155003, 1.595769121605731, 1.8799712059732505, 2.1276921621409746, 2.3499640074665633, 2.553230594569169, 2.741624675377657, 2.9179778223647648, 3.084327759799864, 3.2421975804052945, 3.3927605357798503, 3.536942814987594, 3.6754905804281717, 3.8090153392174084, 3.9380256218873266, 4.062949695165236, 4.184152223255285, 4.3019467360573085, 4.416605124547244, 4.528364985323483, 4.637435380774607, 4.744001413196028, 4.848227898082544, 4.950262344204552, 5.0502373938359835, 5.148272837972733, 5.244477293598906, 5.338949609749503, 5.43178005408458, 5.52305132043052, 5.612839389220734, 5.701214266250859, 5.788240620133882, 5.873978334925127, 5.9584829913142885, 6.0418062873515614, 6.1239964077396865, 6.205098349171872, 6.2851542079433615, 6.364203435048076, 6.442283063141947, 6.519427909073635, 6.595670755121518, 6.671042511610232, 6.74557236319246, 6.8192879007571285, 6.892215240653168, 6.964379132688128, 7.035803058166777, 7.106509319069516, 7.176519119330112, 7.245852639051275, 7.31452910239415, 7.38256683978809, 7.449983345031077, 7.516795327784239, 7.5830187619066365, 7.648668930026066, 7.713760464698126, 7.7783073864671906, 7.842323139109761, 7.905820622310913, 7.96881222199863, 8.03130983853807, 8.09332491296736, 8.154868451438654, 8.215951048012318, 8.27658290593774, 8.33677385754191, 8.396533382835388, 8.455870626935365, 8.51479441639645, 8.573313274531692, 8.63143543579914, 8.689168859322658, 8.746521241609798, 8.803500028524274, 8.860112426565767, 8.916365413505355, 8.972265748421034, 9.027819981174169, 9.083034461364504, 9.137915346798245, 9.192468611501424, 9.246700053307748, 9.300615301048495, 9.354219821369465, 9.407518925198481, 9.46051777388503, 9.51322138503217, 9.565634638039308, 9.617762279373185, 9.669608927583212, 9.721179078076121, 9.772477107663885, 9.823507278897976, 9.874273744202052, 9.924780549814447, 9.97503163955105]  # 101 values up to and including dimension 100
                    ))
    # for dimension >= [77,28], the approximation error of sqrt(N) * ... with [26,32]*N**2 is < 1e-5
    # n=1000: https://www.wolframalpha.com/input?i=sqrt%282%29+*+gamma%28500.5%29+%2F+gamma%28500%29 

    @staticmethod
    def chiN(dimension):
        """approximation of the expectation of norm(randn(dimension)).

        The exact value can be computed by::

            from scipy.special import gamma
            return 2**0.5 * gamma((self.dimension+1) / 2) / gamma(self.dimension / 2)

        The approximation obeys ``chin < chin_hat < (1 + 5e-5) * chin``.

        >>> import cma.utilities.math as um
        ...
        >>> um.Mh.chiN(3) == 1.595769121605731
        True
        >>> um.Mh.chiN(100) == 9.97503163955105
        True
        >>> 31.6148718 < um.Mh.chiN(1000) < 31.6148722  # (um.Mh.chiN(1000), 31.614871896980080)
        True
        >>> len(um.MathHelperFunctions._chiN_dict)  # internal checking
        102
        >>> assert all([-1 / (10*(N+1)**2) < um.Mh.chiN(N) - N**0.5 * (1 - 1. / (4 * N) + 1. / (26 * N**2)) 
        ...            < 1 / (10*(N+1)**2) for N in range(1, len(um.MathHelperFunctions._chiN_dict))])

        """
        try:
            return MathHelperFunctions._chiN_dict[dimension]
        except KeyError:
            assert dimension > 6, dimension
            N = dimension
            # for dim > 4 we have chin < chin_hat < (1 + 5e-5) * chin
            MathHelperFunctions._chiN_dict[dimension] = \
                N**0.5 * (1 - 1. / (4 * N) + 1. / (32 * N**2)) # was 26 was 21
        return MathHelperFunctions._chiN_dict[dimension]
    @staticmethod
    def prctile(data, p_vals=[0, 25, 50, 75, 100], sorted_=False):
        """``prctile(data, 50)`` returns the median, but p_vals can
        also be a sequence.

        Provides for small samples or extremes IMHO better values than
        matplotlib.mlab.prctile or np.percentile, however also slower.

        """
        ps = [p_vals] if np.isscalar(p_vals) else p_vals

        if not sorted_:
            data = sorted(data)
        n = len(data)
        d = []
        for p in ps:
            fi = p * n / 100 - 0.5
            if fi <= 0:  # maybe extrapolate?
                d.append(data[0])
            elif fi >= n - 1:
                d.append(data[-1])
            else:
                i = int(fi)
                d.append((i + 1 - fi) * data[i] + (fi - i) * data[i + 1])
        return d[0] if np.isscalar(p_vals) else d
    @staticmethod
    def iqr(data, percentile_function=np.percentile):  # MathHelperFunctions.prctile
        """interquartile range"""
        q25, q75 = percentile_function(data, [25, 75])
        return np.asarray(q75) - np.asarray(q25)
    @staticmethod
    def interdecilerange(data, percentile_function=np.percentile):
        """return 10% to 90% range width"""
        q10, q90 = percentile_function(data, [10, 90])
        return np.asarray(q90) - np.asarray(q10)
    @staticmethod
    def logit10(x, lower=0, upper=1):
        """map [lower, upper] -> R such that

        ::

            upper - 10^-x  ->   x, and
            lower + 10^-x  ->  -x

        for large enough x. By default, simplifies close to `log10(x / (1 - x))`.

        >>> from cma.utilities.math import Mh
        >>> l, u = -1, 2
        >>> print(Mh.logit10([l+0.01, 0.5, u-0.01], l, u))
        [-1.9949189  0.         1.9949189]

        """
        x = np.asarray(x)
        z = (x - lower) / (upper - lower)  # between 0 and 1
        return np.log10((x - lower)**(1-z) / (upper - x)**z)
        return (1 - z) * np.log10(x - lower) - z * np.log10(upper - x)
    @staticmethod
    def sround(nb):  # TODO: to be vectorized
        """return stochastic round: int(nb) + (rand()<remainder(nb))"""
        return int(nb) + (1 if np.random.rand(1)[0] < (nb % 1) else 0)
    @staticmethod
    def cauchy_with_variance_one():
        n = np.random.randn() / np.random.randn()
        while abs(n) > 1000:
            n = np.random.randn() / np.random.randn()
        return n / 25
    @staticmethod
    def standard_finite_cauchy(size=1):
        try:
            l = len(size)
        except TypeError:
            l = 0

        if l == 0:
            return np.array([MathHelperFunctions.cauchy_with_variance_one() for _i in range(size)])
        elif l == 1:
            return np.array([MathHelperFunctions.cauchy_with_variance_one() for _i in range(size[0])])
        elif l == 2:
            return np.array([[MathHelperFunctions.cauchy_with_variance_one() for _i in range(size[1])]
                         for _j in range(size[0])])
        else:
            raise ValueError('len(size) cannot be larger than two')

Mh = MathHelperFunctions
