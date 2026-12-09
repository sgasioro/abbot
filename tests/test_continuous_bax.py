"""Continuous BAX: SearchSpace, function samples, algorithm goals, and
BAXPolicy(propose="continuous")."""

import pytest
import torch

from abbot import (
    AlgorithmGoal,
    BAXPolicy,
    Campaign,
    ContinuousDomain,
    IntegerDomain,
    LevelSet,
    LinearConstraint,
    NearMinimum,
    OutputSpec,
    ProblemSpec,
    SearchSpace,
    Source,
)
from abbot.analysis import bax_target_region
from abbot.history import History, Record
from abbot.model import ModelListConstructor
from abbot.search import mean_function, region_mask, sample_functions


def _spec(**kw):
    return ProblemSpec(
        domain=[
            ContinuousDomain(name="a", lower=-10.0, upper=10.0),
            ContinuousDomain(name="b", lower=100.0, upper=300.0),
        ],
        outputs=[OutputSpec(name="y", direction="OBSERVE"), OutputSpec(name="z", direction="OBSERVE")],
        **kw,
    )


def _unit(X):
    return torch.stack([(X[:, 0] + 10) / 20, (X[:, 1] - 100) / 200], -1)


def _truth(X):
    u = _unit(torch.as_tensor(X, dtype=torch.double).reshape(-1, 2))
    y = (u[:, 0] - 0.3) ** 2 + (u[:, 1] - 0.6) ** 2  # minimum at (0.3, 0.6)
    z = torch.sin(4 * u[:, 0]) + u[:, 1]
    return torch.stack([y, z], -1)


def _value(Y):
    return Y[:, 0]


def _disc(X):
    """A round region that leaves out the left of the space."""
    u = _unit(torch.as_tensor(X, dtype=torch.double).reshape(-1, 2))
    return (u[:, 0] - 0.75) ** 2 + (u[:, 1] - 0.5) ** 2 <= 0.3**2


def _history(spec, n=12, seed=0, region=None):
    X = SearchSpace(spec, region).sample(n, seed=seed)
    h = History()
    for x, y in zip(X, _truth(X)):
        h.append(Record(candidate=x, observation=None, outputs=y))
    return h


def _model(spec, h):
    return ModelListConstructor(bounds=spec.bounds_tensor()).build(h.designs.double(), h.outputs.double())


# -- SearchSpace ----------------------------------------------------------------------


def test_sample_stays_in_the_region_and_ranges():
    spec = _spec()
    X = SearchSpace(spec, _disc).sample(300, seed=1)
    assert len(X) == 300
    assert _disc(X).all()
    lo, hi = spec.bounds_tensor()
    assert ((X >= lo) & (X <= hi)).all()


def test_minimize_finds_the_minimum_on_odd_scales():
    spec = _spec()
    X, v = SearchSpace(spec).minimize(lambda X: _truth(X)[:, 0], n_samples=200, seed=0)
    assert torch.allclose(_unit(X[:1]), torch.tensor([[0.3, 0.6]], dtype=torch.double), atol=1e-3)
    assert v[0] < 1e-5 and (v[:-1] <= v[1:]).all()  # best first


def test_minimize_stays_in_the_region():
    # The unconstrained minimum (u = 0.3, 0.6) is outside the disc: the answer is on
    # its edge, nearest the minimum, not outside it.
    spec = _spec()
    space = SearchSpace(spec, _disc)
    X, _ = space.minimize(lambda X: _truth(X)[:, 0], n_samples=300, seed=0)
    assert space.contains(X).all()
    u = _unit(X[:1])[0]
    assert abs(float(((u - torch.tensor([0.75, 0.5], dtype=torch.double)) ** 2).sum().sqrt()) - 0.3) < 0.01


def test_minimize_respects_linear_constraints_and_fixed_inputs():
    spec = _spec(domain_constraints=[LinearConstraint({"a": 1.0}, min_val=0.0)])
    space = SearchSpace(spec)
    X, _ = space.minimize(lambda X: _truth(X)[:, 0], n_samples=200, seed=0)
    assert (X[:, 0] >= -1e-6).all() and abs(float(X[0, 0])) < 0.05  # pushed onto a = 0
    pinned = SearchSpace(_spec(), fixed={1: 150.0})
    X, _ = pinned.minimize(lambda X: _truth(X)[:, 0], n_samples=200, seed=0)
    assert torch.allclose(X[:, 1], torch.full_like(X[:, 1], 150.0))


def test_one_bad_start_doesnt_stop_the_others():
    # The gradient is infinite at the first start (u0 = 0.9); searched jointly, that
    # stopped every start where it began.
    spec = _spec()
    space = SearchSpace(spec)

    def fn(X):
        return _truth(X)[:, 0] + 0.01 * torch.sqrt((_unit(X)[:, 0] - 0.9).abs())

    starts = space._from_unit(torch.tensor([[0.9, 0.2], [0.5, 0.5]], dtype=torch.double))
    X, _ = space.minimize(fn, starts=starts, n_starts=2)
    assert torch.allclose(_unit(X[:1]), torch.tensor([[0.3, 0.6]], dtype=torch.double), atol=0.01)


def test_minimize_without_gradients_uses_the_starts():
    spec = _spec()

    def no_grad(X):
        return torch.as_tensor(_truth(X.detach())[:, 0].numpy())

    X, v = SearchSpace(spec).minimize(no_grad, n_samples=100, seed=0, n_starts=3)
    assert len(X) == 3 and torch.isfinite(v).all()


def test_search_space_refuses_integer_inputs():
    spec = ProblemSpec(
        domain=[ContinuousDomain(name="a", lower=0, upper=1), IntegerDomain(name="n", lower=1, upper=5)],
        outputs=[OutputSpec(name="y")],
    )
    with pytest.raises(ValueError, match="continuous inputs"):
        SearchSpace(spec)


def test_region_mask_takes_arrays_and_lists():
    X = torch.zeros(3, 2, dtype=torch.double)
    assert region_mask(lambda X: [True, False, True], X).tolist() == [True, False, True]
    assert region_mask(lambda X: X[:, 0].numpy() > -1, X).all()
    with pytest.raises(ValueError, match="2 values for 3"):
        region_mask(lambda X: [True, False], X)


# -- function samples ---------------------------------------------------------------------


@pytest.mark.slow
def test_gp_sample_functions_are_differentiable_and_match_the_data():
    spec = _spec()
    h = _history(spec, 15)
    model = _model(spec, h)
    fs = sample_functions(model, 4)
    assert len(fs) == 4
    X = h.designs.double()[:5].clone().requires_grad_(True)
    out = fs[0](X)
    assert out.shape == (5, 2)
    out.sum().backward()
    assert X.grad is not None and X.grad.abs().sum() > 0
    with torch.no_grad():  # at the data, the samples agree with the posterior
        post = model.posterior(h.designs.double())
        spread = 4 * post.variance.sqrt().max() + 1e-3
        for f in fs:
            assert ((f(h.designs.double()) - post.mean).abs() <= spread).all()
        assert torch.allclose(mean_function(model)(h.designs.double()), post.mean)
    assert not torch.allclose(fs[0](X.detach() + 1.0), fs[1](X.detach() + 1.0))  # they differ


@pytest.mark.slow
def test_ensemble_sample_functions_are_its_members():
    from abbot.nn import NetEnsembleConstructor

    spec = _spec()
    h = _history(spec, 15)

    def make_net(d_in, d_out):
        return torch.nn.Sequential(torch.nn.Linear(d_in, 16), torch.nn.Tanh(), torch.nn.Linear(16, d_out))

    model = NetEnsembleConstructor(make_net, n_members=3, bounds=spec.bounds_tensor(), epochs=50, seed=0).build(
        h.designs.double(), h.outputs.double()
    )
    X = spec.sample_designs(7, seed=3)
    with torch.no_grad():
        values = model.posterior(X).values  # (members, n, m)
        for i, f in enumerate(sample_functions(model, 3)):
            assert torch.allclose(f(X), values[i])
    assert len(sample_functions(model, 10)) == 3  # no more than it has


# -- goals ------------------------------------------------------------------------------


def test_near_minimum_on_a_grid():
    goal = NearMinimum(lambda Y: Y[:, 0], rel_tol=0.1)
    Y = torch.tensor([[2.0], [1.0], [1.05], [1.2]])
    assert goal.identify_subspace(Y) == [1, 2]
    assert NearMinimum(lambda Y: Y[:, 0], rel_tol=0.0).identify_subspace(Y) == [1]
    with pytest.raises(ValueError):
        NearMinimum(lambda Y: Y[:, 0], rel_tol=-1)


def test_near_minimum_on_a_function_finds_the_minimum_in_the_space():
    spec = _spec()
    space = SearchSpace(spec)
    X = NearMinimum(_value, rel_tol=0.0, n_samples=300).execute(_truth, space)
    assert len(X) >= 1 and space.contains(X).all()
    assert torch.allclose(_unit(X[:1]), torch.tensor([[0.3, 0.6]], dtype=torch.double), atol=1e-3)


def test_algorithm_goal_returns_designs():
    spec = _spec()
    goal = AlgorithmGoal(lambda f, space: space.sample(5, seed=0).numpy())
    X = goal.execute(_truth, SearchSpace(spec))
    assert X.shape == (5, 2) and X.dtype == torch.double


def test_an_algorithm_goal_needs_continuous_proposals():
    with pytest.raises(ValueError, match="propose='continuous'"):
        BAXPolicy(AlgorithmGoal(lambda f, space: None), "MeanBAX")
    with pytest.raises(ValueError, match="candidates="):
        BAXPolicy(LevelSet(0.0), "MeanBAX", propose="continuous", candidates=torch.zeros(3, 2))
    with pytest.raises(ValueError, match="propose must be"):
        BAXPolicy(LevelSet(0.0), "MeanBAX", propose="anywhere")


def test_a_goal_without_identify_subspace_says_so():
    class NoMethod:  # neither a grid goal nor an algorithm
        pass

    spec = _spec()
    h = _history(spec)
    policy = BAXPolicy(NoMethod(), "MeanBAX", n_candidates=64)
    with pytest.raises(TypeError, match="NoMethod has no identify_subspace"):
        policy.suggest(h, spec, _model(spec, h))


# -- the policy ---------------------------------------------------------------------------


def _off_grid(policy, spec, X):
    grid = policy.candidate_grid(spec)
    return torch.cdist(X.cpu(), grid).min(dim=-1).values > 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["US", "MeanBAX", "SwitchBAX", "PSBAX", "InfoBAX"])
def test_every_strategy_proposes_in_the_region(strategy):
    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 10, region=_disc)
    model = _model(spec, h)
    policy = BAXPolicy(
        NearMinimum(_value, 0.01, n_samples=200), strategy, propose="continuous", region=_disc,
        n_candidates=200, n_posterior_samples=4,
    )
    X = policy.suggest(h, spec, model, n=2)
    assert X.shape == (2, 2)
    assert SearchSpace(spec, _disc).contains(X).all()
    assert not torch.allclose(X[0], X[1])
    assert policy.last_acquisition_value.shape == (2,)


@pytest.mark.slow
def test_infobax_proposals_are_off_the_grid():
    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 10)
    model = _model(spec, h)
    goal = NearMinimum(_value, 0.01, n_samples=200)
    policy = BAXPolicy(goal, "InfoBAX", propose="continuous", n_candidates=200, n_posterior_samples=6)
    X = policy.suggest(h, spec, model)
    assert _off_grid(policy, spec, X).all()
    assert float(policy.last_acquisition_value[0]) > 0  # an information gain


def _small_net(d_in, d_out):
    return torch.nn.Sequential(torch.nn.Linear(d_in, 16), torch.nn.Tanh(), torch.nn.Linear(16, d_out))


@pytest.mark.slow
def test_infobax_with_an_ensemble():
    from abbot.nn import NetEnsembleConstructor

    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 12)
    model = NetEnsembleConstructor(_small_net, n_members=3, bounds=spec.bounds_tensor(), epochs=80,
                                   refit_epochs=20, seed=0).build(h.designs.double(), h.outputs.double())
    policy = BAXPolicy(NearMinimum(_value, 0.01, n_samples=200), "InfoBAX", propose="continuous",
                       region=_disc, n_candidates=200, n_posterior_samples=3)
    X = policy.suggest(h, spec, model)
    assert SearchSpace(spec, _disc).contains(X).all()
    assert torch.isfinite(policy.last_acquisition_value).all()


@pytest.mark.slow
def test_a_deep_kernel_has_no_function_samples_yet():
    from abbot.nn import DeepKernelConstructor

    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 12)
    model = DeepKernelConstructor(_small_net, n_features=2, bounds=spec.bounds_tensor(), epochs=20,
                                  seed=0).build(h.designs.double(), h.outputs.double())
    with pytest.raises(NotImplementedError, match="deep-kernel"):
        BAXPolicy(NearMinimum(_value), "PSBAX", propose="continuous", n_candidates=100).suggest(h, spec, model)
    # MeanBAX needs only the mean.
    X = BAXPolicy(NearMinimum(_value, n_samples=100), "MeanBAX", propose="continuous",
                  n_candidates=100).suggest(h, spec, model)
    assert X.shape == (1, 2)


@pytest.mark.slow
def test_designs_an_algorithm_returns_must_meet_the_output_constraints():
    torch.manual_seed(0)
    spec = _spec(output_constraints=[LinearConstraint({"z": 1.0}, min_val=1.3)])
    h = _history(spec, 12)
    model = _model(spec, h)
    seen = {}

    def everywhere(f, space):
        X = space.sample(100, seed=0)
        seen["n"] = len(X)
        return X

    policy = BAXPolicy(AlgorithmGoal(everywhere), "MeanBAX", propose="continuous", n_candidates=100)
    X = policy.suggest(h, spec, model)
    assert seen["n"] == 100
    mean = model.posterior(X).mean.detach()
    assert float(mean[0, 1]) >= 1.3 - 1e-6  # proposed from the designs predicted to meet it


@pytest.mark.slow
def test_a_grid_goal_runs_on_the_grid_plus_the_runs():
    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 10)
    model = _model(spec, h)
    policy = BAXPolicy(LevelSet(0.05, "y", upper=True), "InfoBAX", propose="continuous",
                       n_candidates=200, n_posterior_samples=4)
    X = policy.suggest(h, spec, model)
    assert X.shape == (1, 2) and SearchSpace(spec).contains(X).all()


@pytest.mark.slow
def test_meanbax_keeps_its_distance_from_runs_then_switches():
    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 12)
    model = _model(spec, h)
    goal = NearMinimum(_value, 0.0, n_samples=200)  # the argmin alone
    meanbax = BAXPolicy(goal, "MeanBAX", propose="continuous", n_candidates=200)
    x = meanbax.suggest(h, spec, model)
    assert not meanbax.switched
    # Once the argmin is in flight, it's taken: MeanBAX explores instead.
    x2 = meanbax.suggest(h, spec, model, pending=x)
    assert meanbax.switched
    assert torch.cdist(_unit(x2), _unit(x)).item() > meanbax.min_spacing
    switch = BAXPolicy(goal, "SwitchBAX", propose="continuous", n_candidates=200, n_posterior_samples=3)
    switch.suggest(h, spec, model, pending=x)
    assert switch.switched
    # min_spacing=0 lets it propose the same place again.
    near = BAXPolicy(goal, "MeanBAX", propose="continuous", n_candidates=200, min_spacing=0.0)
    near.suggest(h, spec, model, pending=x)
    assert not near.switched


@pytest.mark.slow
def test_fixed_inputs_and_travel_limits_are_kept():
    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 10)
    model = _model(spec, h)
    policy = BAXPolicy(NearMinimum(_value, 0.01, n_samples=200), "InfoBAX", propose="continuous",
                       n_candidates=200, n_posterior_samples=3)
    X = policy.suggest(h, spec, model, fixed={"b": 150.0})
    assert float(X[0, 1]) == pytest.approx(150.0)
    stepped = ProblemSpec(
        domain=[ContinuousDomain(name="a", lower=-10.0, upper=10.0, max_step=1.0),
                ContinuousDomain(name="b", lower=100.0, upper=300.0)],
        outputs=spec.outputs,
    )
    start = torch.tensor([0.0, 200.0], dtype=torch.double)
    X = policy.suggest(h, stepped, model, within=stepped.reach(start))
    assert abs(float(X[0, 0])) <= 1.0 + 1e-6


@pytest.mark.slow
def test_a_single_network_explores_by_distance():
    from abbot.nn import NetEnsembleConstructor

    torch.manual_seed(0)
    spec = _spec()
    h = _history(spec, 10)

    def make_net(d_in, d_out):
        return torch.nn.Sequential(torch.nn.Linear(d_in, 16), torch.nn.Tanh(), torch.nn.Linear(16, d_out))

    model = NetEnsembleConstructor(make_net, n_members=1, bounds=spec.bounds_tensor(), epochs=50, seed=0).build(
        h.designs.double(), h.outputs.double()
    )
    # min_spacing wider than the space: every design the goal returns is "taken", so
    # MeanBAX explores, and with no uncertainty that's the design farthest from the runs.
    policy = BAXPolicy(NearMinimum(_value, 0.0, n_samples=200), "MeanBAX", propose="continuous",
                       n_candidates=200, min_spacing=2.0)
    x = policy.suggest(h, spec, model)
    assert policy.switched and policy._no_spread
    grid = torch.cat([policy.candidate_grid(spec), h.designs.double()])
    far = torch.cdist(_unit(grid), _unit(h.designs.double())).min(dim=-1).values
    assert torch.allclose(x[0], grid[far.argmax()])


# -- the campaign -------------------------------------------------------------------------


class _Exp:
    @staticmethod
    def run(design):
        y = _truth(torch.tensor([[design["a"], design["b"]]], dtype=torch.double))[0]
        return {"y": float(y[0]), "z": float(y[1])}


@pytest.mark.slow
def test_a_campaign_seeds_and_proposes_inside_the_region():
    torch.manual_seed(0)
    spec = _spec()
    policy = BAXPolicy(NearMinimum(_value, 0.01, n_samples=200), "InfoBAX", propose="continuous",
                       region=_disc, n_candidates=200, n_posterior_samples=3)
    campaign = Campaign(spec, policy)
    for _ in range(8):
        campaign.step(_Exp)
    X = campaign.history.designs.double()
    assert _disc(X).all()
    region = bax_target_region(policy, campaign.current_model(), spec)
    assert region["identified"] >= 1


@pytest.mark.slow
def test_a_grid_policy_with_a_region_proposes_inside_it():
    torch.manual_seed(0)
    spec = _spec()
    policy = BAXPolicy(NearMinimum(_value, 0.01), "MeanBAX", region=_disc, n_candidates=200)
    assert _disc(policy.candidate_grid(spec)).all()
    campaign = Campaign(spec, policy)
    for _ in range(7):
        campaign.step(_Exp)
    assert _disc(campaign.history.designs.double()).all()


def test_the_campaign_refuses_what_continuous_proposals_cant_do():
    spec = ProblemSpec(
        domain=[ContinuousDomain(name="a", lower=0, upper=1)],
        outputs=[OutputSpec(name="y")],
        sources=[Source(name="fid", domain=ContinuousDomain(name="fid", lower=0.1, upper=1.0), target=1.0)],
    )
    with pytest.raises(ValueError, match="sources"):
        Campaign(spec, BAXPolicy(LevelSet(0.0), "MeanBAX", propose="continuous"))
    ints = ProblemSpec(domain=[IntegerDomain(name="n", lower=0, upper=9)], outputs=[OutputSpec(name="y")])
    with pytest.raises(ValueError, match="continuous inputs"):
        Campaign(ints, BAXPolicy(LevelSet(0.0), "MeanBAX", propose="continuous"))
    with pytest.raises(ValueError, match="every candidate"):
        Campaign(_spec(), BAXPolicy(LevelSet(0.0), "MeanBAX", region=lambda X: [False] * len(X)))
