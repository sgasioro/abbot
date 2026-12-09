"""Goal-as-algorithm layer for BAX.

A ``Goal`` identifies the subset of a candidate grid that achieves the user's
goal, given per-candidate predicted outputs ``f`` of shape ``(N, d_y)`` in RAW
objective units. It returns a list of integer indices into the grid (not a mask,
not points) — the contract the BAX acquisition executes on each sampled function.

Ports multibax-sklearn's subset algorithms (``algorithms.py``) onto abbot: abbot
has no sklearn scalers, so ``f`` arrives already in raw units (the ``BAXPolicy``
converts the canonical-space model output before calling the goal, mirroring
multibax's ``SubsetAlgorithm.unnormalize``). ``PercentileSet`` + ``Wishlist`` cover
percentile and multi-band targets.

Beyond the box/threshold builtins, ``FunctionGoal`` wraps an arbitrary
``fn(f, X) -> indices``, so any
goal expressible as "pick indices from (evaluated values, candidates)" is supported
— ``LevelSet`` and ``TopK`` are two ready-made examples. The richer multibax
algorithms (Pareto, etc.) port on demand on the same protocol.

Goals name the outputs they read (``TopK(k=5, output="yield")``,
``BandIntersection({"yield": (0.4, 0.6)})``); integer positions in ``spec.outputs``
order still work. A goal with names is resolved against a spec by ``bind(spec)``,
which ``BAXPolicy`` does for you.
"""

from __future__ import annotations

import copy
import math
from typing import Protocol, runtime_checkable

import torch

from abbot.problem import ProblemSpec

Output = int | str
Bands = list[tuple[float, float]] | dict[str, tuple[float, float]]


def _column(output: Output, names: list[str], goal: str) -> int:
    """A goal's output, by name or position, as a position in ``names``."""
    if isinstance(output, str):
        if output not in names:
            raise ValueError(f"{goal}: {output!r} is not an output (outputs: {names})")
        return names.index(output)
    return output


def _unbound(goal: str, name: str):
    return ValueError(
        f"{goal} reads output {name!r} by name, so it needs the spec's output names: "
        "use it through BAXPolicy, or call goal.bind(spec) first"
    )


def _bands_by_position(bands: Bands, names: list[str], goal: str) -> list[tuple[float, float]]:
    """Named bands as one ``(lo, hi)`` per output (unbanded outputs unbounded)."""
    if not isinstance(bands, dict):
        return list(bands)
    out = [(-math.inf, math.inf)] * len(names)
    for name, (lo, hi) in bands.items():
        out[_column(name, names, goal)] = (float(lo), float(hi))
    return out


@runtime_checkable
class Goal(Protocol):
    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        """Indices of candidates (rows of ``f``) that satisfy the goal.

        ``f``: (N, d_y) predicted outputs in raw units. ``X``: (N, d_x) candidates
        (unused by band/percentile goals; available for x-dependent goals).
        """
        ...


class PercentileSet:
    """Top ``(100 - p)``% of candidates by a single-output score (``PercentileSet1D``).

    Data-relative: the threshold is recomputed from ``f`` on every call, so under
    BAX it differs per posterior sample. Scores one output: ``output`` (a name or
    position), which may be omitted when there is only one.
    """

    def __init__(self, percentile: float = 80.0, output: Output | None = None) -> None:
        self.percentile = percentile
        self.output = output

    def bind(self, spec: ProblemSpec) -> PercentileSet:
        if self.output is None:
            return self
        bound = copy.copy(self)
        bound.output = _column(self.output, spec.output_names, "PercentileSet")
        return bound

    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        f = f.reshape(f.shape[0], -1)
        if isinstance(self.output, str):
            raise _unbound("PercentileSet", self.output)
        if self.output is None and f.shape[1] != 1:
            raise ValueError(
                f"PercentileSet scores one output but f has {f.shape[1]} columns; "
                "say which, e.g. PercentileSet(80, output='yield')."
            )
        col = f[:, 0 if self.output is None else self.output]
        thresh = torch.quantile(col, self.percentile / 100.0)
        return (col >= thresh).nonzero(as_tuple=True)[0].tolist()


class BandIntersection:
    """Candidates inside a ``[lo, hi]`` band on every banded output
    (``multi_level_region_intersection_Nd``).

    ``bounds``: ``{output name: (lo, hi)}``, outputs left out being unbounded; or a
    list with one ``(lo, hi)`` per output, in ``spec.outputs`` order.
    """

    def __init__(self, bounds: Bands) -> None:
        self.bounds = bounds

    def bind(self, spec: ProblemSpec) -> BandIntersection:
        bound = copy.copy(self)
        bound.bounds = _bands_by_position(self.bounds, spec.output_names, "BandIntersection")
        return bound

    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        if isinstance(self.bounds, dict):
            raise _unbound("BandIntersection", next(iter(self.bounds)))
        return _band_indices(f, self.bounds)


class Wishlist:
    """Union of ``BandIntersection`` boxes — OR of AND-boxes (``Wishlist``).

    ``bounds_list``: a list of boxes, each as for :class:`BandIntersection` (named
    bands, or one ``(lo, hi)`` per output); a candidate is in the subset if it
    satisfies ANY one box (on all that box's outputs).
    """

    def __init__(self, bounds_list: list[Bands]) -> None:
        self.bounds_list = bounds_list

    def bind(self, spec: ProblemSpec) -> Wishlist:
        bound = copy.copy(self)
        bound.bounds_list = [
            _bands_by_position(b, spec.output_names, "Wishlist") for b in self.bounds_list
        ]
        return bound

    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        ids: set[int] = set()
        for bounds in self.bounds_list:
            if isinstance(bounds, dict):
                raise _unbound("Wishlist", next(iter(bounds)))
            ids.update(_band_indices(f, bounds))
        return sorted(ids)


class FunctionGoal:
    """Wrap an arbitrary goal function — the general goal-as-algorithm escape hatch.

    ``fn(f, X) -> list[int]`` receives the evaluated outputs ``f`` of shape
    ``(N, d_y)`` (raw units) and the candidate grid ``X`` of shape ``(N, d_x)``, and
    returns target indices. It follows abbot's convention that the goal sees the *evaluated values* (the
    ``BAXPolicy`` pre-evaluates the sampled function on the grid), not a callable —
    which keeps goals model/grid-agnostic and consistent with the box goals above.
    Anything expressible as "pick indices from (values, candidates)" fits: level
    sets, custom top-k, multi-output logic, x-dependent regions, etc.
    """

    def __init__(self, fn) -> None:
        self.fn = fn

    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        return list(self.fn(f.reshape(f.shape[0], -1), X))


class LevelSet:
    """Super-level set on one output: indices where ``f[:, output] >= threshold``.

    ``output`` is a name or a position. (A sub-level set is
    ``LevelSet(threshold, output, upper=True)`` -> ``<=``.)
    """

    def __init__(self, threshold: float, output: Output = 0, upper: bool = False) -> None:
        self.threshold = threshold
        self.output = output
        self.upper = upper

    def bind(self, spec: ProblemSpec) -> LevelSet:
        bound = copy.copy(self)
        bound.output = _column(self.output, spec.output_names, "LevelSet")
        return bound

    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        if isinstance(self.output, str):
            raise _unbound("LevelSet", self.output)
        col = f.reshape(f.shape[0], -1)[:, self.output]
        mask = col <= self.threshold if self.upper else col >= self.threshold
        return mask.nonzero(as_tuple=True)[0].tolist()


class TopK:
    """The ``k`` candidates with the highest (or lowest) value on one output
    (``output``: a name or a position)."""

    def __init__(self, k: int = 1, output: Output = 0, largest: bool = True) -> None:
        self.k = k
        self.output = output
        self.largest = largest

    def bind(self, spec: ProblemSpec) -> TopK:
        bound = copy.copy(self)
        bound.output = _column(self.output, spec.output_names, "TopK")
        return bound

    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        if isinstance(self.output, str):
            raise _unbound("TopK", self.output)
        col = f.reshape(f.shape[0], -1)[:, self.output]
        k = min(self.k, col.numel())
        return torch.topk(col, k, largest=self.largest).indices.tolist()


class AlgorithmGoal:
    """Your own algorithm as a goal (continuous BAX, experimental).

    Write ``fn(f, space)`` as if ``f`` were your experiment: ``f(X)`` returns the
    outputs at designs ``X`` (``(n, d)`` in, ``(n, m)`` out, raw units, columns in
    ``spec.outputs`` order). ``fn`` returns the designs your algorithm finds, a
    ``(k, d)`` tensor or array. abbot calls ``fn`` once per posterior sample, with
    that sample as ``f``.

    ``space`` (a :class:`abbot.search.SearchSpace`) helps you stay in bounds:
    ``space.sample(n)`` draws designs and ``space.minimize(g)`` minimizes a function
    of the design, both inside the spec's ranges and the policy's ``region``.

    Use it with ``BAXPolicy(..., propose="continuous")``. For example, the designs
    within 1% of the lowest ``value`` (what :class:`NearMinimum` does)::

        def near_best(f, space):
            X, v = space.minimize(lambda X: value(f(X)))
            return X[v <= v[0] + 0.01 * v[0].abs()]
    """

    def __init__(self, fn) -> None:
        self.fn = fn

    def execute(self, f, space) -> torch.Tensor:
        X = torch.as_tensor(self.fn(f, space), dtype=torch.double)
        return X.reshape(-1, space.dim)


class NearMinimum:
    """The designs whose ``value`` is within ``rel_tol`` of its minimum.

    ``value`` maps raw outputs ``(n, m)`` (columns in ``spec.outputs`` order) to
    ``n`` numbers. On a grid it selects the grid designs with ``value <= min +
    rel_tol * |min|``. With ``propose="continuous"`` it minimizes ``value`` on each
    posterior sample from the ``n_starts`` best of ``n_samples`` designs and returns
    the local minima within the tolerance, with the drawn designs within it.
    """

    def __init__(
        self, value, rel_tol: float = 0.01, *, n_starts: int = 10, n_samples: int = 1000
    ) -> None:
        if rel_tol < 0:
            raise ValueError(f"rel_tol must be >= 0, got {rel_tol}")
        self.value = value
        self.rel_tol = rel_tol
        self.n_starts = n_starts
        self.n_samples = n_samples

    def _within(self, c: torch.Tensor, best: torch.Tensor) -> torch.Tensor:
        return c <= best + self.rel_tol * best.abs()

    def _value(self, Y: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.value(Y)).reshape(-1)

    def identify_subspace(
        self, f: torch.Tensor, X: torch.Tensor | None = None
    ) -> list[int]:
        c = self._value(f.reshape(f.shape[0], -1)).nan_to_num(float("inf"))
        if not len(c) or not torch.isfinite(c.min()):
            return []
        return self._within(c, c.min()).nonzero(as_tuple=True)[0].tolist()

    def execute(self, f, space) -> torch.Tensor:
        drawn = space.sample(self.n_samples, seed=0)  # the same draw for every sample
        with torch.no_grad():
            c_drawn = self._value(f(drawn)).double().nan_to_num(float("inf"))
        X, c = space.minimize(
            lambda X: self._value(f(X)), starts=drawn, n_starts=self.n_starts
        )
        best = torch.minimum(c.min(), c_drawn.min())
        if not torch.isfinite(best):
            return X[:0]
        return torch.cat([X[self._within(c, best)], drawn[self._within(c_drawn, best)]])


def _band_indices(f: torch.Tensor, bounds: list[tuple[float, float]]) -> list[int]:
    """Rows of ``f`` inside ``[lo, hi]`` on every listed output dimension."""
    f = f.reshape(f.shape[0], -1)
    if len(bounds) != f.shape[1]:
        raise ValueError(
            f"bounds has {len(bounds)} entries but f has {f.shape[1]} outputs."
        )
    mask = torch.ones(f.shape[0], dtype=torch.bool, device=f.device)
    for j, (lo, hi) in enumerate(bounds):
        mask &= (f[:, j] >= lo) & (f[:, j] <= hi)
    return mask.nonzero(as_tuple=True)[0].tolist()


def goals_from_spec(spec: ProblemSpec) -> Wishlist:
    """Build a ``Wishlist`` from a ``ProblemSpec``'s target boxes (OR over boxes).

    Each ``Box`` becomes one AND-across-outputs band; the Wishlist unions them —
    a multi-box OR target maps straight in. Requires ``spec.boxes``. The result is
    bound to ``spec``.
    """
    if not spec.boxes:
        raise ValueError("goals_from_spec requires ProblemSpec.boxes (target bands).")
    return Wishlist([box.band_dict(spec.output_names) for box in spec.boxes]).bind(spec)
