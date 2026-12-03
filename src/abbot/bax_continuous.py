"""Continuous BAX (experimental): ``BAXPolicy(..., propose="continuous")``.

The goal runs on posterior samples as functions (:func:`abbot.search.sample_functions`),
so the designs it returns can be anywhere in the space, and proposals are searched
over the space rather than picked from a grid:

- **InfoBAX** builds, for each sample, the model updated on the sample's values at
  the designs the goal returns on it (as on the grid), then maximizes the expected
  information gain over the space. The gain at a design is a smooth function of it,
  so the search is a multistart gradient search from the best of the grid designs.
- **MeanBAX / PS-BAX** run the goal on the posterior mean / one sample and propose
  from the designs it returns (by the ``in_set`` rule), skipping any within
  ``min_spacing`` of a design already measured or in flight. When none is left, they
  fall back as on the grid: MeanBAX and PS-BAX to uncertainty sampling, SwitchBAX to
  InfoBAX.
- **US** maximizes the posterior uncertainty over the space.

A goal that works on a grid (``identify_subspace``) runs on the policy's candidate
grid plus every design measured or in flight; an :class:`abbot.goal.AlgorithmGoal`
runs on the function itself, inside :class:`abbot.search.SearchSpace`.
"""

from __future__ import annotations

import gc
import logging

import torch

from abbot.feasibility import feasible
from abbot.history import History
from abbot.model import model_device
from abbot.search import SearchSpace, mean_function, sample_functions
from abbot.usability import USABLE_P

logger = logging.getLogger(__name__)

# Restarts of the gradient search for a proposal.
N_RESTARTS = 10


def is_algorithm(goal) -> bool:
    """Whether ``goal`` runs on a function (``execute``) rather than a grid only."""
    return callable(getattr(goal, "execute", None))


def check(policy, spec) -> None:
    """Refuse what continuous proposals can't do yet, before the first run."""
    if spec.sources:
        raise ValueError(
            "propose='continuous' doesn't support sources yet; use propose='grid'"
        )
    SearchSpace(spec, policy.region)  # continuous inputs only


class _Pick:
    """Per-suggest state: the model, the grid the goal runs on, and what's taken."""

    def __init__(self, policy, spec, model, grid, taken, spaced, usability, space):
        self.policy = policy
        self.spec = spec
        self.model = model
        self.grid = grid  # candidate grid + measured + in flight, on the model's device
        self.taken = taken  # measured or in flight (for "farthest")
        self.spaced = spaced  # designs proposals keep min_spacing from
        self.usability = usability
        self.space = space  # where proposals are searched (travel limits, fixed inputs)


def suggest(
    policy,
    history: History,
    spec,
    model,
    n: int = 1,
    *,
    pending=None,
    fixed=None,
    within=None,
    usability=None,
) -> torch.Tensor:
    from abbot.policy import (
        _extend_pending,
        _output_scale,
        _pending_or_none,
        _pinned,
        condition_on_pending,
    )

    check(policy, spec)
    device = model_device(model)
    policy.last_warning = None
    policy._out_scale = _output_scale(history)
    space = SearchSpace(within or spec, policy.region, fixed=_pinned(spec, fixed))
    pending = _pending_or_none(pending, device)
    measured = history.designs.double() if len(history) else torch.empty(0, len(spec.inputs), dtype=torch.double)
    base = policy.candidate_grid(spec)
    picks: list[torch.Tensor] = []
    values: list[float] = []
    switched = False
    for _ in range(n):
        inflight = _extend_pending(pending, picks)
        taken = torch.cat([measured, inflight.cpu()]) if inflight is not None else measured
        spaced = taken if not policy.requery else (inflight.cpu() if inflight is not None else taken[:0])
        grid = torch.cat([base, taken]).unique(dim=0).to(device)
        policy._usable = None
        if usability is not None:
            with torch.no_grad():
                usable = usability(grid) >= USABLE_P
            policy._usable = usable if usable.any() else None
            if policy._usable is None:
                policy._warn("no candidate is likely to give a usable result; ignoring bad regions")
        policy._taken = taken.to(device) if len(taken) else None
        state = _Pick(policy, spec, condition_on_pending(model, inflight), grid, taken,
                      spaced, usability, space)
        x, value, did_switch = _propose(state)
        switched |= did_switch
        picks.append(x.reshape(1, -1).to(device))
        values.append(value)
    policy.switched = switched
    policy.last_acquisition_value = torch.tensor(values, dtype=torch.double)
    return torch.cat(picks)


# -- one proposal --------------------------------------------------------------------


def _propose(state: _Pick) -> tuple[torch.Tensor, float, bool]:
    policy, spec, model = state.policy, state.spec, state.model
    policy._raw_mean_std(model, state.grid, spec)  # sets _no_spread
    strategy = policy.strategy
    if strategy == "US":
        return (*_explore(state), False)
    if strategy == "InfoBAX":
        return (*_infobax(state), False)
    if strategy == "PSBAX":
        f = sample_functions(model, 1, pick="random")[0]
    else:  # MeanBAX, SwitchBAX
        f = mean_function(model)
    X_set = _run_goal(state, f)
    picked = _in_set(state, X_set)
    if picked is not None:
        return (*picked, False)
    if strategy == "SwitchBAX":
        return (*_infobax(state), True)
    return (*_explore(state), True)


def _run_goal(state: _Pick, f) -> torch.Tensor:
    """The designs the goal selects on ``f`` (canonical outputs), as a tensor."""
    policy, spec = state.policy, state.spec

    def f_raw(X):
        return spec.to_raw(f(X.to(state.grid)).reshape(len(X), -1))

    goal = policy._goal_for(spec)
    if is_algorithm(goal):
        X = goal.execute(f_raw, SearchSpace(spec, policy.region)).detach().to(state.grid)
        if not len(X):
            return X
        keep = torch.ones(len(X), dtype=torch.bool, device=X.device)
        if policy._constrains(spec):
            with torch.no_grad():
                keep &= feasible(spec, f_raw(X)).to(X.device)
        if state.usability is not None and policy._usable is not None:
            with torch.no_grad():
                keep &= (state.usability(X) >= USABLE_P).to(X.device)
        return X[keep]
    with torch.no_grad():
        Y = f_raw(state.grid)
    return state.grid[policy._identify(spec, Y, state.grid)]


def _spacing(spec, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Each row of ``a``'s distance to the nearest row of ``b``, in the unit box."""
    if not len(b):
        return torch.full((len(a),), float("inf"), dtype=torch.double, device=a.device)
    bounds = spec.bounds_tensor().to(a)
    span = (bounds[1] - bounds[0]).clamp_min(1e-12)
    return torch.cdist((a - bounds[0]) / span, (b.to(a) - bounds[0]) / span).min(dim=-1).values


def _in_set(state: _Pick, X_set: torch.Tensor):
    """The ``in_set`` rule's pick among the goal's designs that are in the search
    space and not within ``min_spacing`` of a design taken; None if there is none."""
    policy, spec = state.policy, state.spec
    if not len(X_set):
        return None
    X_set = X_set[state.space.contains(X_set).to(X_set.device)]
    X_set = X_set[_spacing(spec, X_set, state.spaced) >= policy.min_spacing]
    if not len(X_set):
        return None
    _, std = policy._raw_mean_std(state.model, X_set, spec)
    rel = (std / policy._out_scale.to(std)).mean(dim=-1)
    score = policy._in_set_acq(spec, X_set, list(range(len(X_set))), rel)
    best = int(score.argmax())
    return X_set[best], float(score[best])


def _maximize(state: _Pick, acq) -> tuple[torch.Tensor, float]:
    """``acq`` (``(n, d) -> n``, times the chance of a usable result with bad
    regions) maximized over the search space, from the best of the grid."""
    usability = state.usability

    def objective(X):
        X = X.to(state.grid)
        value = acq(X)
        if usability is not None and state.policy._usable is not None:
            value = value * usability(X).reshape(-1)
        return -value

    starts = state.grid[state.space.contains(state.grid).to(state.grid.device)]
    if len(starts) < N_RESTARTS:
        starts = torch.cat([starts.cpu(), state.space.sample(state.policy.n_candidates, seed=0)])
    X, v = state.space.minimize(objective, starts=starts.cpu(), n_starts=N_RESTARTS)
    return X[0], float(-v[0])


def _explore(state: _Pick) -> tuple[torch.Tensor, float]:
    """Uncertainty sampling over the space; with no uncertainty (one network), the
    grid design farthest from the runs."""
    policy, spec, model = state.policy, state.spec, state.model
    if policy._no_spread:
        grid = state.grid[state.space.contains(state.grid).to(state.grid.device)]
        if not len(grid):
            grid = state.space.sample(policy.n_candidates, seed=0).to(state.grid)
        far = _spacing(spec, grid, state.taken)
        best = int(far.argmax())
        return grid[best], float(far[best])
    scale = policy._out_scale

    def rel_std(X):
        std = model.posterior(X).variance.clamp_min(1e-12).sqrt().reshape(len(X), -1)
        return (std / scale.to(std)).mean(dim=-1)

    return _maximize(state, rel_std)


def _infobax(state: _Pick) -> tuple[torch.Tensor, float]:
    """Expected information gain about the goal's designs, maximized over the space."""
    from abbot.policy import _FANTASY_JITTER, _condition

    policy, model = state.policy, state.model
    control = getattr(model, "refit_control", None)
    before = control() if callable(control) else model
    fantasies = []
    n = policy.n_posterior_samples
    failed = 0
    for f in sample_functions(model, n):
        X_set = _run_goal(state, f)
        if not len(X_set):
            fantasies.append(None)  # no execution info: entropy unchanged
            continue
        with torch.no_grad():
            Y_set = f(X_set).reshape(len(X_set), -1).detach()
        try:
            fantasies.append(_condition(model, X_set.double(), Y_set, noise=_FANTASY_JITTER))
        except Exception:
            logger.exception("InfoBAX fantasy conditioning failed for a sample.")
            failed += 1
            fantasies.append(None)
        gc.collect(1)
    conditioned = sum(m is not None for m in fantasies)
    if not conditioned:
        if failed:
            raise RuntimeError(
                f"InfoBAX: conditioning {type(model).__name__} failed for every "
                "posterior sample, so there is no information gain to rank by"
            )
        policy._warn(
            f"the goal selects nothing on any of {len(fantasies)} posterior samples; "
            "proposing by uncertainty instead"
        )
        return _explore(state)
    n_samples = len(fantasies)

    def log_std(m, X, noise):
        var = m.posterior(X).variance.reshape(len(X), -1)
        return 0.5 * torch.log(var.clamp_min(1e-12) + noise)

    def eig(X):
        with torch.no_grad():
            noise = policy._measurement_noise(model, X).to(X)
        h0 = log_std(before, X, noise)
        h = h0 * (n_samples - conditioned)  # samples with no information: unchanged
        for m in fantasies:
            if m is not None:
                h = h + log_std(m, X, noise)
        return (h0 - h / n_samples).mean(dim=-1)

    return _maximize(state, eig)
