"""Continuous BAX building blocks (experimental): where an algorithm searches, and
posterior samples as functions.

:class:`SearchSpace` is the space a continuous BAX algorithm, and the acquisition
optimizer, search: the spec's ranges and linear constraints, plus an optional known
``region`` (a function of the design that says which designs may be run, e.g. a
stability map). It draws designs (:meth:`SearchSpace.sample`) and minimizes a
function of the design from several starts (:meth:`SearchSpace.minimize`), always
returning designs inside it.

:func:`sample_functions` gives posterior samples as functions you can evaluate at
any design: an ensemble's members (``abbot.nn``), or pathwise samples of a GP
(BoTorch's Matheron paths). An algorithm runs on each, so the designs it returns
can be anywhere in the space, not only on a grid.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable

import numpy as np
import torch

from abbot.problem import ContinuousDomain, ProblemSpec

logger = logging.getLogger(__name__)

Region = Callable[[torch.Tensor], object]  # (n, d) designs -> (n,) bools


def region_mask(region: Region | None, X: torch.Tensor) -> torch.Tensor:
    """``region(X)`` for the rows of ``X`` as a boolean CPU tensor (all True
    without a region). ``region`` may return a tensor, an array or a list."""
    X = X.detach().double().reshape(len(X), -1).cpu()
    if region is None:
        return torch.ones(len(X), dtype=torch.bool)
    ok = region(X)
    if torch.is_tensor(ok):
        ok = ok.detach().cpu()
    ok = torch.as_tensor(np.asarray(ok), dtype=torch.bool).reshape(-1)
    if len(ok) != len(X):
        raise ValueError(f"region returned {len(ok)} values for {len(X)} designs")
    return ok


class SearchSpace:
    """The designs a continuous BAX algorithm may return, and the proposal searches.

    ``spec`` gives the ranges and linear ``domain_constraints``; ``region`` (optional)
    is a function of an ``(n, d)`` tensor of designs (in the spec's units, columns in
    ``spec.domain`` order) returning ``n`` booleans, True where a design may be run.
    ``fixed`` (``{position: value}``) holds inputs at given values.

    Only continuous inputs are supported for now.
    """

    def __init__(
        self,
        spec: ProblemSpec,
        region: Region | None = None,
        fixed: dict[int, float] | None = None,
    ) -> None:
        other = [d.name for d in spec.inputs if not isinstance(d, ContinuousDomain)]
        if other:
            raise ValueError(
                f"continuous BAX needs continuous inputs; {other} are not. Use "
                "propose='grid' for now."
            )
        self.spec = spec
        self.region = region
        self.fixed = dict(fixed or {})
        self.bounds = spec.bounds_tensor()

    @property
    def dim(self) -> int:
        return self.bounds.shape[-1]

    # -- membership --

    def in_region(self, X: torch.Tensor) -> torch.Tensor:
        """``region(X)`` as a boolean tensor (all True without a region)."""
        return region_mask(self.region, X)

    def contains(self, X: torch.Tensor) -> torch.Tensor:
        """Which rows of ``X`` lie in the space: ranges, linear constraints, fixed
        inputs and region."""
        X = X.detach().double().reshape(-1, self.dim).cpu()
        lo, hi = self.bounds
        tol = 1e-9 * (hi - lo).clamp_min(1.0)
        ok = ((X >= lo - tol) & (X <= hi + tol)).all(-1)
        ok &= self.spec._feasible(X)
        for j, v in self.fixed.items():
            ok &= (X[:, j] - v).abs() <= 1e-9 * max(1.0, abs(v))
        if ok.any():
            ok[ok.clone()] = self.in_region(X[ok])
        return ok

    # -- drawing --

    def sample(self, n: int, seed: int | None = None) -> torch.Tensor:
        """``n`` designs in the space (scrambled Sobol, or uniform on a polytope with
        linear constraints), kept where the region allows them."""
        if seed is None:
            seed = int(torch.randint(2**31 - 1, (1,)))
        kept, have = [], 0
        for attempt in range(50):
            X = self.spec._sample(max(n, 256), seed + attempt, self.fixed)
            X = X[self.contains(X)]
            kept.append(X)
            have += len(X)
            if have >= n:
                return torch.cat(kept)[:n]
        if have:
            return torch.cat(kept)
        raise ValueError(
            "no design satisfies the region (and constraints) in 50 draws; check that "
            "region(X) returns True somewhere inside the spec's ranges"
        )

    # -- minimizing --

    def _to_unit(self, X):
        lo, hi = self.bounds.to(X)
        return (X - lo) / (hi - lo).clamp_min(1e-12)

    def _from_unit(self, U):
        lo, hi = self.bounds.to(U)
        return lo + U * (hi - lo)

    def _unit_constraints(self):
        """The spec's linear constraints on the unit box (``x = lo + u * span``)."""
        cons = self.spec.inequality_constraints()
        if not cons:
            return None
        lo, hi = self.bounds
        span = hi - lo
        out = []
        for idx, coef, rhs in cons:
            out.append((idx, coef * span[idx], float(rhs - (coef * lo[idx]).sum())))
        return out

    def _pull_in(self, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
        """The point nearest ``end`` on the segment from ``start`` (in the space)
        that lies in the space, by bisection."""
        if self.contains(end.unsqueeze(0))[0]:
            return end
        good, bad = 0.0, 1.0
        for _ in range(30):
            t = (good + bad) / 2
            if self.contains((start + t * (end - start)).unsqueeze(0))[0]:
                good = t
            else:
                bad = t
        return start + good * (end - start)

    def minimize(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        starts: torch.Tensor | None = None,
        n_starts: int = 10,
        n_samples: int = 1000,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Minimize ``fn`` over the space from several starts.

        ``fn`` maps an ``(n, d)`` tensor of designs to ``n`` values; it is
        differentiated when it can be (a function of a model's predictions is). The
        starts are the ``n_starts`` best of ``starts`` (default: ``n_samples``
        designs drawn from the space); each is improved by L-BFGS-B (SLSQP with
        linear constraints) and, if it leaves the region, pulled back toward its
        start. Returns ``(X, values)``, the improved starts, best first.
        """
        from botorch.generation.gen import gen_candidates_scipy

        X0 = self.sample(n_samples, seed) if starts is None else starts.detach().double().cpu()
        X0 = X0[self.contains(X0)]
        if not len(X0):
            X0 = self.sample(n_samples, seed)
        with torch.no_grad():
            v0 = torch.as_tensor(_batched(fn, X0)).double().reshape(-1)
        v0 = v0.nan_to_num(float("inf"))
        best = v0.argsort()[: min(n_starts, len(v0))]
        X0, v0 = X0[best], v0[best]
        lower = torch.zeros(self.dim, dtype=torch.double)
        upper = torch.ones(self.dim, dtype=torch.double)
        U0 = self._to_unit(X0)
        for j, v in self.fixed.items():
            u = float(self._to_unit(torch.full((self.dim,), v, dtype=torch.double))[j])
            lower[j] = upper[j] = u
            U0[:, j] = u

        def neg(U):  # (b, 1, d) on the unit box -> (b,), to maximize
            return -fn(self._from_unit(U.reshape(-1, self.dim))).reshape(-1)

        # One search per start: searched jointly (one L-BFGS over the sum), a start
        # whose line search fails stops them all where they began.
        # A search that stops early (scipy's "ABNORMAL" line search) is harmless:
        # its end is kept only if it's better than its start, below.
        from botorch.exceptions.warnings import OptimizationWarning

        ends = []
        for u0 in U0:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", OptimizationWarning)
                    U, _ = gen_candidates_scipy(
                        u0.reshape(1, 1, -1),
                        neg,
                        lower_bounds=lower,
                        upper_bounds=upper,
                        inequality_constraints=self._unit_constraints(),
                    )
                for w in caught:
                    if issubclass(w.category, OptimizationWarning):
                        logger.debug("SearchSpace.minimize: %s", w.message)
                    else:
                        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
                ends.append(U.detach().reshape(self.dim))
            except Exception as exc:  # noqa: BLE001 - e.g. fn isn't differentiable
                logger.info("SearchSpace.minimize: no gradient search (%s); using the start.", exc)
                ends.append(u0)
        X = self._from_unit(torch.stack(ends))
        X = torch.stack([self._pull_in(a, b) for a, b in zip(X0, X)])
        with torch.no_grad():
            v = torch.as_tensor(_batched(fn, X)).double().reshape(-1).nan_to_num(float("inf"))
        worse = v > v0  # a pull-back can end worse than the start: keep the start
        X[worse], v[worse] = X0[worse], v0[worse]
        order = v.argsort()
        return X[order], v[order]


def _batched(fn, X: torch.Tensor, size: int = 4096) -> torch.Tensor:
    """``fn`` over the rows of ``X`` in chunks, concatenated."""
    if len(X) <= size:
        return torch.as_tensor(fn(X)).reshape(-1)
    return torch.cat([torch.as_tensor(fn(X[i : i + size])).reshape(-1) for i in range(0, len(X), size)])


# -- posterior samples as functions -----------------------------------------------


def _is_ensemble(model) -> bool:
    from botorch.models.ensemble import EnsembleModel

    return isinstance(model, EnsembleModel)


def _member_function(model, i: int):
    """Sample ``i`` of an ensemble model, as a function ``(n, d) -> (n, m)``."""
    own = getattr(model, "sample_function", None)
    if callable(own):
        return own(i)

    def f(X):
        return model.forward(X.to(model_dtype(model)))[..., i, :, :]

    return f


def model_dtype(model) -> torch.dtype:
    for p in model.parameters():
        return p.dtype
    return torch.double


def _path_function(model, device):
    """One pathwise (Matheron) posterior sample of a GP, as a function."""
    from botorch.sampling.pathwise.posterior_samplers import get_matheron_path_model

    if any(getattr(m, "feature_net", None) is not None for m in model.modules()):
        # Its kernel works on network features; BoTorch's paths would ignore them.
        raise NotImplementedError(
            "continuous BAX can't draw function samples from a deep-kernel model yet; "
            "use a GP or a network ensemble"
        )
    try:
        path = get_matheron_path_model(model, sample_shape=torch.Size([1]))
    except Exception as exc:
        raise NotImplementedError(
            f"continuous BAX can't draw function samples from {type(model).__name__} "
            f"({exc}); use a GP (ModelListGP or SingleTaskGP) or a network ensemble"
        ) from exc

    def f(X):
        out = path(X.to(device))
        return out.reshape(*out.shape[-2:]) if out.dim() > 2 else out

    return f


def sample_functions(model, n: int, *, pick: str = "first") -> list[Callable]:
    """``n`` posterior samples of ``model`` as functions ``(k, d) -> (k, m)`` in the
    model's (canonical) output units, differentiable in the design.

    An ensemble (``abbot.nn``) gives its members, the first ``n`` (``pick="first"``)
    or ``n`` at random (``pick="random"``); a GP gives ``n`` pathwise samples.
    """
    from abbot.model import model_device

    if _is_ensemble(model):
        total = getattr(model, "num_samples", None)
        if total is None:
            raise NotImplementedError(f"{type(model).__name__} doesn't say how many samples it has")
        if pick == "random":
            idx = torch.randperm(total)[: min(n, total)].tolist()
        else:
            idx = list(range(min(n, total)))
        return [_member_function(model, i) for i in idx]
    device = model_device(model)
    return [_path_function(model, device) for _ in range(n)]


def mean_function(model) -> Callable:
    """The posterior mean of ``model`` as a function ``(k, d) -> (k, m)``."""

    def f(X):
        return model.posterior(X).mean.reshape(len(X), -1)

    return f


__all__ = ["SearchSpace", "mean_function", "region_mask", "sample_functions"]
