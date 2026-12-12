from __future__ import annotations
import numpy as np
from scipy.special import betaln
from scipy.optimize import nnls
from scipy.stats import beta as beta_distribution

FINE_PARENT = {
    'Basophil': 'Granulocyte', 'Eosinophil': 'Granulocyte', 'Neutrophil': 'Granulocyte',
    'Erythroid progenitor': 'Erythroid progenitor', 'Megakaryocyte': 'Megakaryocyte',
    'HSC/MPP': 'Progenitor', 'Lymphoid progenitor': 'Progenitor', 'Myeloid progenitor': 'Progenitor',
    'Memory B cell': 'B cell', 'Naive B cell': 'B cell',
    'Memory CD4 T cell': 'CD4 T cell', 'Naive CD4 T cell': 'CD4 T cell', 'Regulatory T cell': 'CD4 T cell',
    'Memory CD8 T cell': 'CD8 T cell', 'Naive CD8 T cell': 'CD8 T cell',
    'Monocyte': 'Monocyte', 'NK cell': 'NK cell'}


def enough(sites):
    return ((sites > 0).sum() >= 50) and (sites.sum() >= 100)


def codex_nnls(A, x, n):
    """Exact incumbent NNLS: weights sqrt(min(sites,20)), >=50 regions and >=100 sites, normalized."""
    valid = (n > 0) & np.isfinite(A).all(1)
    if valid.sum() < 50 or n[valid].sum() < 100:
        return None
    weight = np.sqrt(np.minimum(n[valid], 20))
    try:
        coefficients = nnls(A[valid] * weight[:, None], x[valid] * weight, maxiter=10000)[0]
    except RuntimeError:
        return None
    return coefficients / coefficients.sum() if coefficients.sum() > 0 else None


def calibrated_nnls(A, x, n):
    """NNLS with a free per-sample methylation offset b: x ~ b + A @ alpha, alpha >= 0.

    b absorbs a global shift between the sample platform and the references.  It is profiled out
    exactly by weighted centering of x and the columns of A; only alpha is normalized.
    """
    valid = (n > 0) & np.isfinite(A).all(1)
    if valid.sum() < 50 or n[valid].sum() < 100:
        return None
    weight = np.sqrt(np.minimum(n[valid], 20))
    w2 = weight ** 2 / (weight ** 2).sum()
    Av, xv = A[valid], x[valid]
    Ac, xc = Av - w2 @ Av, xv - w2 @ xv
    try:
        coefficients = nnls(Ac * weight[:, None], xc * weight, maxiter=10000)[0]
    except RuntimeError:
        return None
    return coefficients / coefficients.sum() if coefficients.sum() > 0 else None


def em_mixture(L, weight, iterations=3000, tolerance=1e-8):
    """Maximum-likelihood mixture proportions for per-read class likelihoods (SQUAREM-accelerated EM)."""
    K = L.shape[1]

    def step(a):
        denominator = L @ a
        g = a * ((weight / np.maximum(denominator, 1e-300)) @ L)
        return g / g.sum()

    def loglik(a):
        return float(weight @ np.log(np.maximum(L @ a, 1e-300)))

    a = np.full(K, 1.0 / K)
    current = loglik(a)
    for _ in range(iterations // 3):
        a1 = step(a)
        a2 = step(a1)
        r = a1 - a
        v = a2 - a1 - r
        norm_v = np.sqrt((v * v).sum())
        if norm_v < 1e-14:
            a = a2
            break
        alpha = -np.sqrt((r * r).sum()) / norm_v
        proposal = np.clip(a - 2 * alpha * r + alpha * alpha * v, 0, None)
        if proposal.sum() <= 0:
            proposal = a2
        proposal = step(proposal / proposal.sum())
        value = loglik(proposal)
        if not np.isfinite(value) or value < current - 1e-10:
            proposal, value = a2, loglik(a2)
        change = np.abs(proposal - a).max()
        a, current = proposal, value
        if change < tolerance:
            break
    denominator = L @ a
    responsibility_mass = a * ((weight / np.maximum(denominator, 1e-300)) @ L)
    return a, current, responsibility_mass


class ReadMixture:
    """Bayesian read-level beta-binomial mixture.

    Each read (or composite read for multi-read regions) originates from one reference state.
    Its methylated-CpG count is beta-binomial around the state's reference mean; the overdispersion
    combines intra-read correlation (rho, chosen per sample by profile likelihood) and reference
    uncertainty (lambda times the shrunken between-study variance).  Fractions are maximum-likelihood
    under a flat Dirichlet prior; a tempered Dirichlet approximation gives credible intervals.
    """

    def __init__(self, A, V, lam=1.0, rho_grid=(0.02, 0.1, 0.25, 0.45, 0.65, 0.85), threshold=0.0,
                 temper=1.0, composite_cap=3.0, outlier=0.0):
        self.A = np.clip(np.asarray(A, np.float64), 0.005, 0.995)
        self.V = np.asarray(V, np.float64)
        self.lam, self.rho_grid, self.threshold = lam, tuple(rho_grid), threshold
        self.temper, self.composite_cap, self.outlier = temper, composite_cap, outlier
        q = self.A * (1 - self.A)
        self.extra = np.minimum(lam * self.V / q, 0.95)

    def fit(self, sites, calls, meth, positions):
        """positions index rows of A/V; sites/calls/meth are the observed counts at those rows."""
        keep = (sites > 0) & (calls > 0)
        if keep.sum() < 50 or sites[keep].sum() < 100:
            return None
        positions, s, c, m = positions[keep], sites[keep].astype(np.float64), calls[keep].astype(np.float64), meth[keep].astype(np.float64)
        reads = np.maximum(1.0, np.rint(c / s))
        weight = np.minimum(reads, self.composite_cap)
        mbar, cbar = m / reads, c / reads
        mu, extra = self.A[positions], self.extra[positions]
        best = None
        for rho in self.rho_grid:
            reff = rho + (1 - rho) * extra
            kappa = 1.0 / reff - 1.0
            a, b = mu * kappa, (1 - mu) * kappa
            logL = betaln(mbar[:, None] + a, (cbar - mbar)[:, None] + b) - betaln(a, b)
            if self.outlier > 0:
                # Robust likelihood: a region is uninformative (uniform read methylation) with probability eps,
                # which caps the influence of regions where the reference is wrong for this sample.
                background = betaln(mbar + 1.0, cbar - mbar + 1.0) - betaln(1.0, 1.0)
                logL = np.logaddexp(np.log1p(-self.outlier) + logL, np.log(self.outlier) + background[:, None])
            top = logL.max(1)
            L = np.exp(logL - top[:, None])
            alpha, ll, mass = em_mixture(L, weight)
            ll += float(weight @ top)
            if best is None or ll > best[2]:
                best = (rho, alpha, ll, mass)
        rho, alpha, ll, mass = best
        if self.threshold > 0:
            alpha = np.where(alpha >= self.threshold, alpha, 0)
            alpha = alpha / alpha.sum() if alpha.sum() > 0 else best[1]
        concentration = 1.0 + self.temper * mass
        return dict(alpha=alpha, rho=rho, loglik=ll, concentration=concentration, regions=int(keep.sum()))

    @staticmethod
    def interval(concentration, level=0.9):
        total = concentration.sum()
        lower = beta_distribution.ppf((1 - level) / 2, concentration, total - concentration)
        upper = beta_distribution.ppf(1 - (1 - level) / 2, concentration, total - concentration)
        return lower, upper


def mask_unsupported(pred, supported, sites):
    pred = np.where(supported[None, :], pred, 0.0)
    pred = pred / np.maximum(pred.sum(1, keepdims=True), 1e-12)
    ok = np.array([enough(s) for s in sites.astype(np.float64)])
    pred[~ok] = np.nan
    return pred
