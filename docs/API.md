# abbot API — stability contract

This document is the **public API contract** for `abbot` 0.1.x. It states what you
can build on with confidence, what may still change, and what is internal. If a
name is importable from the top-level `abbot` package (see `abbot.__all__`), it is
part of the public surface described here.

Audience: people integrating abbot into a lab workflow, a notebook, or another
tool. For the *why* behind the architecture, see the top-level `README.md`.

## Stability tiers

### Stable — safe to build on
Breaking changes to these only on a minor-version bump before 1.0, and never
without a deprecation period.

| Area | Public surface |
| --- | --- |
| Problem definition | `ProblemSpec`, `OutputSpec`, `ContinuousDomain`, `IntegerDomain`, `EnumeratedDomain`, `StructuredDomain`, `Box`, `LinearConstraint`, `InequalitySpec` (soft-deprecated), `Source` (provisional, see below) |
| Session (ask/tell) | `Campaign` (`suggest`, `ingest`, `fail`, `cancel`, `outstanding`, `step`, `record`, `seed`, `load_history`, `recommend`, `result`, `state`, `current_model`, `scored_history`, `pending_count`, `add_hook`), `Candidate`, `CampaignResult`, `CampaignState` |
| Training targets | `Campaign(..., targets=)` / `Targets` (`(history, spec) -> Y` or `(Y, Yvar)`), `apply_targets` |
| Blocking driver | `run_campaign(spec, experiment, *, n_shots, batch_size, ...)`, `drive(campaign, experiment, evaluate, *, n_total, batch_size, on_persistent_fault, should_continue)` (the one blocking loop; `run_campaign` and the UI `RunController` run on it), `PersistentFaultError` |
| Spec-derived defaults | `default_policy`, `default_constructor`, `default_initial_designs`, `ProblemSpec.sample_designs` — what `Campaign(spec)` / `run_campaign` use when `policy` / `model_constructor` / `initial_designs` / `evaluate` are omitted |
| Policies | `Policy` (protocol: `suggest(history, spec, model, n, *, pending)` / `ingest`; optional `fixed=`, `last_acquisition_value`), `SimpleBO`, `ParetoBO`, `UncertaintySampling`, `BAXPolicy` (+ `candidates=`, `noise_at=`, `in_set=`, `candidate_grid`, `collected_count`), `abbot.policy.condition_on_pending` |
| BAX goals | `Goal` (protocol; optional `bind(spec)` to resolve output names), `PercentileSet`, `BandIntersection`, `Wishlist`, `FunctionGoal`, `LevelSet`, `TopK`, `goals_from_spec` |
| Surrogate seam | `ModelConstructor` (protocol: `build` + `provides_uq`), `SingleTaskGPConstructor`, `ModelListConstructor`, `EnsembleConstructor`, `MultiSourceGPConstructor` (provisional; formerly `MultiFidelityGPConstructor`, kept as an alias), `default_constructor` |
| Experiment seams | `Experiment` (protocol: `run(design) -> outputs or observation`, optional `cost(design)`), `BatchExperiment` (protocol: `run_batch(designs) -> list`, for hardware that runs several at once), `Supervisor(faults=, stops=)` (fault checks and stop rules, see [Supervisors](#supervisors-faults-and-stops); any callable `(history) -> Verdict` is also accepted), `Verdict`, `ManualExperiment`, `TensorExperiment`, `CommandExperiment(command, spec=, timeout=, cwd=, env=, shell=)` (a command run for each design, `{name}` for each value, printing its outputs as JSON on its last line; see [A command as the experiment](#a-command-as-the-experiment)); mocks for offline runs: `MockAnalyticExperiment` (a seeded formula over any spec; with sources, cheap runs are biased and `cost` simulates a cost ratio), `MockDatasetExperiment` (replays known results for a fixed set of designs; `.candidates`, `.from_history`) |
| Run data | `History`, `Record`, `DataStore`, `ResumeMismatchError` |
| Import/export | `abbot.io.spec_to_json` / `spec_from_json`, `history_to_csv` / `history_from_csv`, `spec_history_to_csv` / `spec_history_from_csv` |
| Live analysis | `abbot.analysis.convergence`, `hypervolume`, `recommended_set`, `parity`, `slice_1d`, `slice_2d`, `bax_target_region` |
| Plots | `abbot.plots.model`, `progress`, `check` (matplotlib figures) |

### Provisional — may change
Useful and tested, but the surface is still settling; pin a version if you depend
on them.

- **`abbot.interop.*`** — the gest-api / Xopt field map (`spec_to_vocs`,
  `vocs_to_spec`), both directions of the generator bridge (`CorePolicyGenerator`:
  abbot in Xopt's loop; `GestGeneratorPolicy`: Xopt's generators in abbot's loop,
  see below), `EvaluatorExperiment(evaluator, vocs)` (an Xopt evaluator as an
  abbot experiment) and the SBI adapter (`PosteriorSampler`, `sbi_evaluate`,
  `TrainedPosterior`). These track external packages, which move.
- **`abbot.composite`** (`composite_evaluate`, `Rescore`, `ObjectiveReducer`) —
  composite objectives; the reducer-mount API may grow
  (e.g. reducing inside the acquisition).
- **`abbot.supervision`** — the fault checks `per_shot`, `stall_monitor`,
  `drift_monitor`, `consecutive_fault_monitor`, `standard_supervisor`; the stop
  rules `cost_cap`, `acquisition_monitor`, `target_reached`, `no_improvement`,
  `min_runs` (`Verdict.stop`); `all_of`, `any_of`, and `bind`. The default fault thresholds were calibrated on
  one small-angle scattering benchmark; treat them as starting points.
- **Prior means** — `default_constructor(spec, prior_mean=, fit_prior_scale=)`
  and the constructors' `prior_mean=`. New.
- **Correlated outputs** — `default_constructor(spec, correlated=True)`,
  `MultiTaskGPConstructor(spec, rank=)`. New.
- **Neural-network surrogates** — `abbot.nn` (`NetEnsembleConstructor`,
  `MCDropoutConstructor`, `DeepKernelConstructor`, `adam`). Experimental: the
  options and defaults will move as people use it. See
  [Neural-network surrogates](#neural-network-surrogates-experimental). New.
- **Continuous BAX** — `BAXPolicy(propose="continuous", region=, min_spacing=)`,
  `AlgorithmGoal`, `NearMinimum`, `SearchSpace`, `abbot.search`. Experimental.
  See [Continuous BAX](#continuous-bax-experimental). New.
- **GPU** — `Campaign(device=)`, `run_campaign(device=)`, `Campaign.device`,
  `abbot.model.model_device`, and `device=` on `abbot.session.fit_model` and
  `abbot.usability.fit_usability`. See [Fitting on a GPU](#fitting-on-a-gpu). New.
- **Faults and bad regions** — `Campaign.resolve`, `Campaign.halted_on`,
  `Verdict(bad_region=)`, `per_shot(..., bad_region=)`, `Record.bad_region`,
  `Record.excluded`,
  `History.judged`, `abbot.usability`, and the policies' `usability=`. New.
- **Travel limits** — `max_step` on domains, `ProblemSpec.reach` /
  `out_of_reach` / `has_travel_limits`, and the optional `within=` argument of
  `Policy.suggest`. New.
- **Diagnostics** — `Campaign.check()` and `abbot.diagnostics` (`check`,
  `CheckReport`, `Finding`, `OutputFit`; see below). New; the wording of findings
  and the thresholds may change.
- **`abbot.cost`** (`CostModel`, `FixedCost`, `CallableCost`, `FittedCost`,
  `PowerLawCost`, `SourceCost`), `Record.cost` / `Record.acquisition` and the timing
  fields, `SimpleBO` / `ParetoBO(cost_model=)` — new.
- **Agent access** — `abbot.agent` (`Workspace`, `SPEC_GUIDE`, `PLANNING_GUIDE`) and the MCP server
  `abbot.agent.server` (`build_server`, the `abbot-mcp` command; `abbot[mcp]`). New;
  tool names and the shape of their results may change.
- **`abbot.ui.*`** — the NiceGUI app is an application, not a programmatic API. Drive
  the engine through `Campaign`, not by importing UI internals. Two entry points are
  public and new: `abbot.ui.serve(campaign=None, experiment=None, *, spec=None,
  evaluate=None, name=None, host=, port=, show=)` opens the UI from Python, and
  `python -m abbot.ui --experiment module:Name [--spec spec.json]` adds your
  experiment (an object with `run(design)` / `run_batch(designs)`, or a class or
  function making one from the spec). Its declared spec (`spec=`, `--spec`, or a
  `spec` attribute) bounds every campaign it runs.
- **`abbot.acq_opt.*`** (`CandidateOptimizer`, `Continuous`, `DiscreteArgmax`,
  `default_optimizer`) — the seam is stable. `Continuous` now covers mixed spaces
  (integer inputs relaxed then rounded; enumerated inputs alongside continuous ones
  enumerated via `optimize_acqf_mixed`, up to 256 combinations), and `optimize` takes
  an optional `fixed_features={position: value}`.
- **Source variables** (`Source`, `ProblemSpec.sources`, `spec.design_names` /
  `source_names` / `target_features` / `at_target`, `CampaignResult.run_at_target` /
  `target_std`), `MultiSourceGPConstructor`, `SimpleBO(choose_sources=,
  n_candidates=)`, `BAXPolicy(cost_model=, choose_sources=, source_levels=)` /
  `BAXPolicy.proposal_set`, and `.source_cost` on both — new.

### Private — do not touch
Anything with a leading underscore is internal and may change without notice,
including names that happen to be reachable (`Campaign._propose`,
`BAXPolicy._acquisition`, `BAXPolicy._collected`, `*._pending`, …). A few are
exercised by white-box tests; that is not a promise to external callers. Use the
public method with the same intent instead:

| If you reached for… | Use instead |
| --- | --- |
| `Campaign._safe_fit()` | `Campaign.current_model()` |
| `BAXPolicy._ensure_grid(spec)` | `BAXPolicy.candidate_grid(spec)` |
| `BAXPolicy._raw_mean_std(...)` / `._collected` / `._acquisition(...)` | `abbot.analysis.bax_target_region(policy, model, spec)` / `BAXPolicy.collected_count` |
| writing `Campaign._pending` / `._inflight` to inject a result | `Campaign.record(x, y)` |

(`_safe_fit` and `_ensure_grid` currently remain as thin deprecated aliases; they
will be removed in a future minor version.)

## Naming: `OutputSpec` / `outputs=` is canonical

A `ProblemSpec` is defined by its **outputs** — every measured quantity the
surrogate models (one GP column each, in `spec.outputs` order). Use:

```python
ProblemSpec(domain=[...], outputs=[OutputSpec(name="yield", direction="MAXIMIZE")])
```

`direction` is `"MAXIMIZE"` / `"MINIMIZE"` for an **optimized objective**,
`"TARGET"` for an objective to bring **as close as possible to a value**, or
`"OBSERVE"` for a **modeled-but-not-optimized** output (a feature a BAX `Goal`
consumes, or an output that only has to stay within bounds).

### Aiming at a value

`OutputSpec(name="size", target=40)` (giving `target` implies
`direction="TARGET"`) asks for the setting whose `size` is nearest 40. The
surrogate models `size` itself, and the policies score a value by its distance:
`spec.objective_view` gives `-|size - 40|`, and `SimpleBO` / `ParetoBO` apply the
same scoring to posterior samples (an MC objective), so the improvement is in how
much nearer a design gets. A target combines with bounds, output constraints and
other objectives (`ParetoBO` maps the trade-off between nearness and, say, cost).
The best so far (`analysis.convergence`) and the recommendation are the runs
nearest the target, and `target_reached(0.5)` reads its value as a tolerance
(within 0.5 of the target). Two things don't take one: choosing sources (entropy
search needs an objective to maximize; `SimpleBO(choose_sources=False)` runs every
proposal at the target source), and the Xopt export. To map *every* setting near
a value rather than find the one nearest, use a band goal (`BAXPolicy`).

- `ObjectiveSpec` and the `objectives=` constructor keyword are **soft-deprecated
  aliases**, kept for backward compatibility. They still work and will not be
  removed in 0.1.x, but new code and docs should use `OutputSpec` / `outputs=`.
- **Outputs vs. objectives are distinct, not aliases.** The *objectives* are the
  subset of outputs with a non-`OBSERVE` direction — the ones BO/MO optimize
  (a `TARGET` output is one, modeled unflipped). So
  `spec.n_outputs` ≥ `spec.n_objectives`, and the derived members come in matching
  pairs: `output_names` / `objective_indices()`, `n_outputs` / `n_objectives`,
  `output_signs()` (all columns) / `objective_signs()` (the optimized subset). A
  pure-BAX spec is all-`OBSERVE`: `n_objectives == 0`, and `recommend()` returns
  `[]` (handover is the goal's job, not a single best point).

## Constraints

Constraints sit next to what they constrain, and are named by name:

```python
ProblemSpec(
    domain=[ContinuousDomain(name="temp", ...), ContinuousDomain(name="conc", ...)],
    outputs=[
        OutputSpec(name="yield", direction="MAXIMIZE"),
        OutputSpec(name="purity", direction="OBSERVE", min_val=0.9),
    ],
    domain_constraints=[LinearConstraint({"temp": 1, "conc": 2}, max_val=100)],
    output_constraints=[LinearConstraint({"yield": 1, "purity": -50}, min_val=0)],
)
```

- **A bound on one output** is `OutputSpec(min_val=..., max_val=...)`, in raw
  units. Any output can carry one; an `OBSERVE` output with bounds is a pure
  constraint.
- **`output_constraints`**: `LinearConstraint`s over output names, for bounds on a
  combination of outputs.
- **`domain_constraints`**: `LinearConstraint`s over design variable (or source)
  names. These are hard: no proposal or seed breaks them. `constraints=` is the old
  name and `InequalitySpec` (positions instead of names) the old form; both are
  still accepted.
- A name in the wrong list is an error that says which list it belongs in.

Output constraints are learned like the outputs: a design's chance of satisfying
them comes from the model (`abbot.feasibility`). What uses them:

| | With output constraints |
| --- | --- |
| `SimpleBO`, `ParetoBO` | Constrained log-NEI / log-NEHVI: improvement only counts where the constraints hold, weighted by the chance they do. Until a run at the target satisfies them (and without a `ref_point` for `ParetoBO`), proposals maximize the chance that a design will, favoring designs where that chance is uncertain. `ParetoBO` infers the reference point from the runs that satisfy them. |
| `SimpleBO` with sources | Entropy search weighted by the chance of satisfying the constraints at the target, with the best value sampled over designs likely to (an approximation). |
| `BAXPolicy` | The goal runs only on designs whose outputs satisfy the constraints: on the posterior mean (MeanBAX) and on each posterior sample (InfoBAX). So `TopK(k=5)` is the five best designs that satisfy them. `respect_constraints=False` lets the goal see every design, for bounds you want to map rather than filter by. When the constraints leave the goal nothing to select, `last_warning` says so (on the policy and the `Campaign`), and `bax_target_region` reports the goal's count before them as `before_constraints`. |
| `recommend` / `result()` | Only designs with at least a 50% chance (observed: that satisfied them) are ranked. If none, the design with the best chance (smallest observed violation) is returned, `CampaignResult.feasible` is `[False]`, and `Campaign.last_warning` says so. `CampaignResult.p_feasible` holds the chances. |
| `convergence`, `hypervolume` | Count only runs that satisfied the constraints. |
| VOCS, self-describing CSV | Output bounds round-trip. Linear constraints are refused rather than dropped (VOCS has none; use the JSON spec). |

`UncertaintySampling` ignores output constraints: it explores the model.

Independently of constraints: when the goal selects nothing on any posterior
sample, InfoBAX has no information to rank by, so it proposes by uncertainty and
says so in `last_warning` (before, it picked an arbitrary grid point).

## Names, not positions

The spec, its constraints and the goals refer to variables and outputs by name:

```python
ContinuousDomain(name="conc", lower=1e-4, upper=1.0, log=True)
Box({"yield": (0.4, 0.6)})                 # outputs left out are unbounded
TopK(k=5, output="yield"); LevelSet(0.9, output="purity"); PercentileSet(80, output="yield")
BandIntersection({"yield": (0.4, 0.6), "purity": (0.9, 1.0)})
Wishlist([{"yield": (0.4, 0.6)}, {"purity": (0.95, 1.0)}])
campaign.suggest(2, fixed={"temp": 30})
```

- **Positions still work** (`TopK(output=0)`, `Box(lower=[...], upper=[...])`,
  band lists with one entry per output). A goal with names is resolved by
  `goal.bind(spec)`, which `BAXPolicy` calls; using it unbound raises an error
  that says so. A custom goal can define `bind` the same way.
- **`log=True`** on a `ContinuousDomain` or `IntegerDomain` (positive bounds): the
  default models see `log10` of it, initial designs and BAX grids are log-uniform,
  and `Continuous` starts its restarts from log-uniform draws (when no enumerated
  input needs enumerating), so a narrow optimum in a low decade isn't missed. VOCS
  has no log scale: `spec_to_vocs` warns and exports it linearly. The CSV keeps
  it.
- **`fixed={name: value}`** on `Campaign.suggest` and `step` holds inputs at given
  values for those candidates (today's sample temperature, a setting you can't
  change); the policy chooses the rest. Values are checked against their
  domains. Queued seeds take the fixed values (redrawn if that breaks a domain
  constraint); a queued retry re-runs one design, so it waits for a `suggest` it
  matches. Fixing a source overrides the policy's choice of it. Every builtin
  policy accepts `fixed`; `BAXPolicy` proposes from its grid, so it can only fix
  integer or enumerated variables (the grid takes their allowed values) or values
  in a `candidates=` grid, and says so otherwise. A custom policy without `fixed=`
  is refused when it's used.

## Categories (labeled values)

```python
EnumeratedDomain(name="solvent", values=["water", "ethanol", "dmso"])
campaign.suggest(1)                               # [{"temp": 41.2, "solvent": "ethanol"}]
campaign.suggest(1, fixed={"solvent": "water"})
Source(domain=EnumeratedDomain(name="code", values=["dft", "xtb"]), target="dft")
```

- **Numbers or labels.** An `EnumeratedDomain` with numbers is an ordered grid
  (nearby values are expected to behave alike). One with labels is a set of
  categories. The default models give categories a categorical kernel
  (BoTorch's `MixedSingleTaskGP`; inside the multi-fidelity models, a categorical
  kernel times the fidelity kernel), which learns how alike each pair of labels is
  instead of assuming an order.
- **Designs carry labels**: `suggest`, `outstanding`, `state().pending`,
  `experiment.run(design)`, `record({...}, y)`, `fixed=`, `seed([...])` /
  `initial_designs=[...]` (lists of dicts) and the CSVs. Tensors inside the loop
  (history records, `CampaignResult.designs`, policies, models) carry each label's
  **code**, its position in `values`. `spec.as_dict(x)` and `spec.as_tensor(design)`
  convert; `EnumeratedDomain.encode` / `decode` do one value.
- **`TensorExperiment(experiment, spec=spec)`** hands a vector experiment the codes;
  without `spec=` it refuses labels.
- **Domain constraints** can't name a labeled variable (a linear constraint can't
  weigh labels).
- **Sources** can be labeled; they are unordered, and `target` is a label.
- **Files:** a CSV enumerated row is labels if any value isn't a number. VOCS keeps
  values as a set, so `vocs_to_spec` sorts labels for a stable order. Changing the
  order of `values` changes the codes, so a store won't resume across it (the
  fingerprint differs).

## Travel limits

```python
ContinuousDomain(name="quad_k1", lower=-5, upper=5, max_step=0.5)
campaign = Campaign(spec, initial_designs=[{"quad_k1": 1.2, ...}])  # where it is now
```

`max_step` limits how far a design variable moves between consecutive runs, in its
own units: hardware that can only travel so far per step. It applies to
`ContinuousDomain`, `IntegerDomain` (at least 1) and numeric `EnumeratedDomain`s,
not to labels or sources.
- **From where:** the design issued (or recorded) most recently, which is where
  the hardware is. With several designs outstanding, each new one is a step from
  the last issued; a batch is a walk, each design a step from the one before.
- **Every policy:** the builtins search only the designs in reach
  (`spec.reach(position)`, passed to them as `within=`): BO, ParetoBO and
  uncertainty sampling optimize over it, and BAX keeps to grid points in it. Each
  step is chosen afresh after the last measurement, greedily: the best design in
  reach, not the one that heads furthest toward the best overall (a choice of
  method; a far-off target is reached by following the acquisition). Only when
  every grid point in reach is measured does BAX head for its best candidate,
  re-measuring the nearby point closest to it on the way. A policy that doesn't take `within=`
  (a custom one, an Xopt generator) has any design out of reach moved to the
  nearest one in reach, with a warning; a sequential Xopt generator then resets.
- **A start is required:** abbot can't know where the hardware is. Pass
  `initial_designs` starting with the current settings, or `record` a run first;
  otherwise the first `suggest` says so. There are no default seeds (they'd be
  out of reach); until a model can be fitted, proposals are random within reach.
- **Checks:** seeds must walk (each a step from the one before), `fixed=` values
  must be in reach, and a queued retry whose design is out of reach by then is
  dropped with a warning (the run stays failed).
- **Files:** the JSON spec and the CSV keep `max_step`. VOCS has no travel limits:
  `spec_to_vocs` warns, and in Xopt the generator's `max_travel_distances` is the
  equivalent (a fraction of each range there).

## Prior means

```python
def yield_model(x):                      # {variable name: tensor}, raw units
    return 0.9 - ((x["temp"] - 55) / 20) ** 2

Campaign(spec, model_constructor=default_constructor(spec, prior_mean={"yield": yield_model}))
```

A GP normally starts from a constant. With `prior_mean`, an output's GP starts
from a model you supply instead (a physics model, a fit to an earlier dataset) and
learns how the data differ from it. With few runs that's often a large gain.
- **The function** takes `{variable name: tensor}` in raw units and returns the
  output's raw values; never pre-negate a minimized output. Labeled variables
  arrive as codes. Write it in torch: proposals are optimized by gradient, so it
  has to take batches and be differentiable. It's tried on a few designs when the
  constructor is built, so a broken one fails there.
- **What's learned:** the model is `scale · prior(x) + offset + g(x)`, with `g` an
  ordinary GP. `g` learns any smooth difference from the prior, but only near the
  data: far from any run, a GP drifts back to its mean. The offset (always learned)
  and the scale (with `fit_prior_scale=True`) carry corrections to unexplored
  regions: a prior off by a constant, or right in shape but wrong in amplitude.
  The scale is off by default because with very few runs, "scale the prior down"
  and "let `g` cancel part of it" explain the same data.
- **Uncertainty** is the GP's on the difference; the prior's own uncertainty isn't
  known. The model is still a standard BoTorch GP (the prior is its mean module,
  as with Xopt's `CustomMean`), so every policy, InfoBAX's conditioning and
  `campaign.check()` work unchanged.
- **Scope:** `default_constructor` without sources; `SingleTaskGPConstructor` and
  `ModelListConstructor` take `prior_mean=` too, as functions of the raw input
  tensor in maximize-canonical space.

**Warm start from an earlier campaign.** An earlier campaign's model can be the
prior:

```python
earlier = old_campaign.current_model()          # maximize-canonical
sign = float(spec.output_signs()[0])            # back to raw units

def prior(x):
    X = torch.stack([x[n] for n in spec.variable_names], dim=-1)
    return sign * earlier.posterior(X).mean[..., 0]
```

When you have the earlier data, a source is often the better choice: declare
`sources=[Source(domain=EnumeratedDomain(name="batch", values=["2025", "2026"]),
target="2026")]` and load the old runs with `batch="2025"`. The model then learns
how closely the two relate and leans on the old data only as far as it holds,
whereas a prior mean trusts it fully, up to the offset (and scale). Prefer a prior
mean when the old knowledge is a model rather than data, the old dataset is too
large to refit alongside, or the two are known to differ only slightly. With a
source, pass `BAXPolicy(..., choose_sources=False)` or `SimpleBO(choose_sources=False)`
so the campaign never proposes the old system.

## Correlated outputs

```python
Campaign(spec, model_constructor=default_constructor(spec, correlated=True))
```

By default each output gets its own GP, so a run's yield says nothing about its
selectivity. `correlated=True` (or `MultiTaskGPConstructor(spec)`) models every
output in one GP that learns how they correlate (BoTorch's `MultiTaskGP`, the
output as the task), so each output informs the others. Use it for outputs driven
by the same physics: summaries of one posterior, yield and selectivity, two
detectors on one beam.

**Not the same as source variables.** Both use BoTorch's `MultiTaskGP`, with a
different "task":

| | [Source variables](#column-contract) | Correlated outputs |
| --- | --- | --- |
| A task is | where a measurement came from: a fidelity, or a related system (another code, an earlier catalyst) | which output |
| What's shared | one output across sources: runs elsewhere inform the target | one run across outputs: each output informs the others |
| Outputs are modeled | separately, one source-aware GP each | jointly, in one GP |
| Model | `MultiSourceGPConstructor` (the default with sources) | `MultiTaskGPConstructor` (`correlated=True`) |

The two are independent ideas; one model doing both (multitask over outputs *and*
sources) isn't supported yet, so `correlated=True` refuses a spec with sources.

- **Each output keeps its own scale:** outputs are standardized separately, and
  predictions come back in each output's units.
- **Noise.** With per-run variances (`output_vars` in `ingest`), each output gets
  its own. Without them, the model learns *one noise fraction* for every output: a
  single noise level in standardized units, so an output with relatively more
  scatter than the others is modeled with the same fraction. BoTorch's per-output
  noise model fails when conditioning (as of 0.18), which InfoBAX and pending
  designs rely on. When outputs differ a lot in how noisy they are, pass
  `output_vars`, or use the default independent models.
- **Correlations of either sign.** abbot uses an unconstrained output covariance
  (BoTorch's default allows only positive correlations), started at the outputs'
  empirical correlation so fits are repeatable. Minimized outputs, which the model
  sees negated, only flip the sign of their learned correlations: the fit and the
  predictions are exactly the same otherwise. (BoTorch's positive-only kernel
  couldn't, and was markedly worse on a toy with an anticorrelated output.)
- **Why not `KroneckerMultiTaskGP`:** as of BoTorch 0.18 it can't be conditioned
  on new data (InfoBAX and pending designs need that), ignores per-run variances,
  and refuses posterior transforms.
- **Cost:** the model holds `runs × outputs` rows. InfoBAX samples one joint
  posterior over the grid and every output: about 1.2 s per proposal on a
  1000-point grid with 3 outputs and 20 runs, against 0.35 s with independent
  models.
- **`campaign.check()`** holds out whole runs (every output of a run together) for
  leave-one-out; holding out one output alone would let the run's other outputs
  predict it.
- **Works with** every policy, output constraints (their joint samples use the
  correlation), labeled and `log=True` inputs, travel limits and bad regions.
  **Not yet:** source variables, `prior_mean`.
- `rank=` sets the rank of the learned output covariance (default: full).

## A command as the experiment

```python
from abbot import Campaign, CommandExperiment

rig = CommandExperiment("./measure.sh {temp} {conc:.3f}", spec=spec, timeout=600)
campaign = Campaign(spec)
campaign.step(rig)
```

- **Each `{name}`** is filled with the design's value (format specs like `:.3f`
  work), one argument per word, so no value is split or read by a shell. Write a
  literal brace as `{{` or `}}`. `shell=True` runs it through the shell (pipes,
  `&&`), with each value quoted. The design also goes to stdin as JSON.
- **The last line printed is the result**, as JSON: `{"yield": 0.82}`, a list in
  `spec.outputs` order, or a number for one output. Earlier lines are free for
  logging. `"cost"` in the object is recorded as the run's cost (unless an output
  has that name). With `spec`, other keys are kept with the run (`record.aux`)
  instead of refused, and the `{names}` are checked against the variables up
  front.
- **A failed run** (a non-zero exit, no JSON, past `timeout`) raises with the
  reason and the end of stderr, so the campaign records a fault and retries.
- **In the UI:** `python -m abbot.ui --command "./measure.sh {temp} {conc}"
  [--timeout 600] [--spec rig.json]`. Without `--spec`, the knobs start as the
  command's names, in its order, with ranges for you to set (whole-number Steps
  for a `{n:d}`); the Start step
  checks the command's names against the knobs.

### An Xopt evaluator as the experiment

```python
from abbot.interop.xopt import EvaluatorExperiment

experiment = EvaluatorExperiment(evaluator, vocs)   # or a plain function(inputs) -> dict
campaign = Campaign(experiment.spec)
campaign.step(experiment)
```

It calls the evaluator's `function` with its `function_kwargs` (not
`Evaluator.evaluate`, which turns an exception into a value), so a failed run is
a fault abbot retries. `experiment.spec` comes from the VOCS: the result's other
keys (`xopt_runtime`, ...) are kept with the run, and in the UI
(`serve(experiment=experiment)`, or `--experiment lab:experiment`) the setup is
held to the VOCS. A `vectorized` evaluator gets each batch in one call, as a
DataFrame.

## Xopt's generators in abbot's loop

```python
from abbot.interop.xopt import GestGeneratorPolicy
from xopt.generators.sequential.neldermead import NelderMeadGenerator
from xopt.generators.bayesian.expected_improvement import ExpectedImprovementGenerator

Campaign(spec, GestGeneratorPolicy(NelderMeadGenerator))
Campaign(spec, GestGeneratorPolicy(ExpectedImprovementGenerator, turbo_controller="optimize"))
```

`GestGeneratorPolicy` runs any gest-api generator (Nelder-Mead, RCDS, extremum
seeking, genetic algorithms, Xopt's BO with TuRBO or time dependence) under
abbot's loop, supervisors, store and UI. Pass a generator class (built on first
use from the spec, with your keyword arguments) or one built on
`GestGeneratorPolicy.vocs_for(spec)`.

- **`needs_model = False`.** A policy with its own model, or none, sets this, and
  the campaign skips its fit when proposing and passes `model=None`.
  Recommendations and the UI still fit abbot's model on the results.
- **Data.** Before each proposal the generator gets every clean record it hasn't
  seen. A resumed campaign hands a new generator the whole history.
- **Sequential generators** (Nelder-Mead, RCDS, extremum seeking) go one design at
  a time; several at once, or another while one is outstanding, is refused. They
  start from the best run they're given. A result they didn't propose (a
  `record` of an outside run) resets them, with a `last_warning`.
- **Labeled variables** reach the generator as codes, because Xopt's generators
  expect numbers.
- **Not supported:** `fixed=`, source variables, and what VOCS can't hold
  (domain and output linear constraints, integer domains).

## Agent access (MCP)

```bash
pip install "abbot[mcp]"
abbot-mcp setup     # Claude Code: register the server, install the abbot skill
abbot-mcp start     # open Claude Code here to plan a campaign
```

`setup` registers the server for all your folders (user scope) as this
environment's Python running `-m abbot.agent --dir ~/abbot-campaigns` (`--dir` to
choose), so it works without the environment activated, and installs the skill in
`~/.claude/skills/abbot`. It says what it will change and asks first; a second run
changes nothing, and an edited skill is only replaced if you agree. `start` runs
setup if it's missing, then opens `claude` on the skill (`/abbot`), which asks
the planning questions (`abbot-mcp start "anneal films with measure.py"` fills in
the task).

The server itself is `abbot-mcp --dir ~/abbot-campaigns` (or `python -m
abbot.agent`), over stdio. Other MCP clients take that command in their server config
(`{"command": "abbot-mcp", "args": ["--dir", "..."]}`). The server's tools are one
call each on a `Workspace`, which can also be used directly from Python:

- **Campaigns by name.** `create_campaign(name, spec, goal=, strategy=, model=,
  initial_designs=, max_retries=)` saves `<dir>/<name>/campaign.json` (how to
  rebuild it) and a `DataStore` beside it. Every later call reopens the campaign by
  name, so a restarted server, or another session, carries on where it stopped,
  outstanding designs and halts included. `list_campaigns` shows them. The UI
  (`python -m abbot.ui`) saves in and opens from the same folder. A process holds a
  campaign while it has it open (`<name>/.lock`, its process id): another server or
  UI is told who has it, and `Workspace.close(name)` lets go.
- **The spec and goal are JSON.** The spec is a `ProblemSpec` as JSON
  (`spec_guide` has examples; `spec_schema` the full schema). A goal is one of
  `band`, `level`, `topk` or `percentile` (the UI's goal kinds), and makes the
  campaign a `BAXPolicy` with the given `strategy`; without one the spec's default
  policy optimizes. `model` is `"default"` or `"correlated"`.
- **The loop.** `suggest(name, n, fixed=)` returns `{"id", "design"}` items;
  `report_result(name, id, outputs, cost=)` takes raw outputs by name;
  `report_failure`, `cancel`, `add_results` (runs measured outside the loop) and
  `resolve_halt(name, answer, reason=)` complete it. These reply with a short
  state (runs, outstanding designs, any halt) without fitting the model;
  `status`, `recommend`, `check_model` and `history` (CSV) read.
- **Fixing a value.** `correct_result(name, run, outputs, reason=)` corrects a run
  already reported (by the id `suggest` gave it), keeping the old values on the
  run; the reply shows what changed.
- **Plots.** `plot(name, kind=, output=, variables=, at=)` saves a PNG in
  `<dir>/<name>/plots/` (`model`, `progress` or `check`; see [Plots](#plots)) and
  replies with its path and the image, so the agent can look at it and tell the
  person where it is.
- **Changing the spec.** A campaign's spec is fixed. To narrow a range or add an
  output, create a new campaign with `results_from=<old name>`: the measured runs
  that fit the new spec are copied, and the reply counts what was skipped and why.
- **Errors reach the agent** with abbot's message (an unknown name, a halt to
  resolve, a design that isn't outstanding), so it can correct itself.
- **Planning with the person.** `spec_guide` opens with the questions to settle
  before writing a spec: the knobs and the ranges the apparatus can reach, what's
  measured, the goal, travel limits and unsafe settings, failure modes, budget,
  earlier results, and who runs each experiment (`abbot.agent.PLANNING_GUIDE`).
  The `plan_campaign` prompt starts that conversation from the person's side
  (`/mcp__abbot__plan_campaign` in Claude Code). For Claude Code, the repository's
  `skills/abbot` skill (installed by `abbot-mcp setup`, or copy it to
  `~/.claude/skills/abbot/`) connects the server if it isn't connected yet, then
  follows the same questions.
- **People decide.** The server's instructions ask the agent to confirm with the
  person before resolving a halt as a bad region, and before creating a campaign
  from a spec it inferred.
- **Not exposed:** custom models, `FunctionGoal`, composite measurements and
  supervisors with fault checks or stop rules. Use the Python API for those.

## Supervisors: faults and stops

A `Supervisor` watches a campaign. It holds two kinds of rule:

```python
from abbot import Supervisor
from abbot.supervision import all_of, min_runs, no_improvement, per_shot, stall_monitor, target_reached

campaign = Campaign(spec, supervisor=Supervisor(
    faults=[per_shot(detector), stall_monitor(spec.bounds_tensor())],
    stops=[target_reached(0.95), all_of(no_improvement(10), min_runs(30))],
))
```

- **`faults=`: fault checks.** Is the run usable? `retry` keeps the latest run out
  of the model and re-runs it; `halt` ends the campaign until a person resumes it;
  `bad_region` says the design itself gives nothing usable (see
  [Faults and bad regions](#faults-and-bad-regions)).
  `standard_supervisor(bounds, detector)` is a `Supervisor` with the usual four
  (`per_shot`, `stall_monitor`, `drift_monitor`, `consecutive_fault_monitor`).
- **`stops=`: stop rules.** Is the campaign done? A `stop` ends it normally:
  `drive` and `run_campaign` return, and `campaign.stopped` holds the reason.
- **Lists mean "any".** Any fault check can reject or halt; any stop rule can end
  the campaign. For "and", `all_of(...)` stops only when every stop rule inside
  agrees, which sets a floor: `all_of(no_improvement(10), min_runs(30))` won't
  stop before 30 runs. `any_of(...)` is "or", for nesting inside `all_of`. Keep
  fault checks out of `all_of`: they never say stop, so they'd block it.
- **Faults come first.** A run a fault check rejects is marked before the stop
  rules look, so it can't satisfy one. On a halt, the stop rules aren't asked.
- **Each rule is a callable `(history) -> Verdict`,** so a custom one is a
  function. A bare rule is also accepted as `supervisor=`, as before.
  `any_of` over fault checks still merges every field, so older code that combines
  everything with it keeps working, without the fault-first ordering.

## Faults and bad regions

Two different things can go wrong, and abbot treats them differently:

| | The apparatus failed | The design gives no usable result |
| --- | --- | --- |
| Examples | a stuck shutter, a killed job, a detector glitch | a dark region, a sample that decomposes |
| Says so | `experiment.run` raises, `campaign.fail(id, ...)`, a fault check's `retry` | a fault check's `bad_region`, or a person |
| What abbot does | retries the design `max_retries` times, then halts for a person | records a bad-region run, no retry; learns to avoid the region |
| The run | a fault: out of every model | out of the output models; trains the usability model |

**Retries, then a person.** `Campaign(..., max_retries=1)` is how many automatic
retries a failing design gets, for errors and fault-check flags alike (`0`: halt on
the first). When they're used up, the campaign halts, `campaign.halted_on` names
the design, and a person answers with `campaign.resolve(...)`:

| Answer | When | Effect |
| --- | --- | --- |
| `resolve("retry")` | the apparatus was the problem and is fixed | the design runs next, retries counted afresh |
| `resolve("exclude")` | the apparatus is fine; skip this design | not run again; its runs stay faults, marked `Record.excluded`; proposals treat it as in flight, so they steer away |
| `resolve("bad_region", reason="dark")` | the design itself is the cause | its runs become bad-region runs |

- **A halt is saved with the store.** A campaign rebuilt on it is still halted,
  with `halted_on` and the UI banner as before, until someone answers; `drive`
  won't start it. Rerunning the same `run_campaign` call is the answer "fixed,
  retry" (as "fix the cause and rerun" always said): the halted design runs first.
- **Other halts** (a pre-run check, a stall or drift monitor) aren't about one
  design and only take `"retry"`: carry on.
- **The UI's halt banner** has the three answers as buttons.
- **Unattended runs:** `drive(..., on_persistent_fault="continue")` answers
  `"exclude"` and carries on.

**Bad-region runs.** A fault check that knows the design is the cause says so
directly, and the run is recorded with no retry and no halt:

```python
per_shot(is_dark, bad_region="dark: no signal")  # a flagged shot is a bad-region run
lambda history: Verdict(bad_region=True)          # or a rule of your own
```

- **The reason is for people:** it's shown in the history, the UI and `check()`.
  The model only sees that the run was bad; `True` is stored as `"bad region"`.
- **Ambiguous detectors** (a flat profile from a dark region or a closed shutter)
  should stay plain fault checks: retries, a halt, and the person's
  `resolve("bad_region")` when the design is the cause. abbot never decides
  the hardware is fine on its own.
- **A retry outranks a bad region** when rules disagree about the same run: while
  any check suspects the apparatus, "the design is the cause" can't be trusted. If
  the re-run is still flagged only as a bad region, it's recorded as one.
- **The record:** `Record.bad_region` holds the reason. `History.clean` leaves
  bad-region runs out (it's what the output models train on); `History.judged`
  is every run that isn't a fault.
- **Stop rules and `consecutive_fault_monitor`** ignore bad-region runs.

**The usability model.** With at least one bad-region run and one usable run,
abbot fits a classifier of where runs give usable results: a two-class GP with
Dirichlet-based classification (GPyTorch's `DirichletClassificationLikelihood`,
built from BoTorch's `SingleTaskGP`), on the judged runs. Its `P(usable)` steers
the campaign:

| Where | With bad regions |
| --- | --- |
| `SimpleBO`, `ParetoBO` | log-acquisition + log P(usable) (the entropy search with sources: × P) |
| `UncertaintySampling` | posterior std × P(usable) |
| `BAXPolicy` | candidates below 50% are left out of the goal and the proposals |
| `recommend`, `result()` | only designs at 50% or more are ranked; `result().p_usable` gives the chance |
| `campaign.check()` | a note with the bad-region count, reasons and where |

- **Weighting, not a cutoff,** for proposals: they can still test the edge of a
  region, so a boundary learned from two runs isn't fixed for good.
- **A custom policy** gets `usability=` if its `suggest` takes it (call it on
  designs for P(usable); `.log_prob` for the log). One that doesn't is warned
  about once.
- **`campaign.current_usability()`** is the fitted model (cached like
  `current_model()`), or `None` without bad-region runs.

## Diagnostics and stopping

```python
from abbot.supervision import no_improvement, target_reached

campaign = Campaign(spec, supervisor=Supervisor(stops=[target_reached(0.95), no_improvement(15)]))
print(campaign.check())
```

**Stopping on the results.** Both rules read the raw measurements of clean runs
that satisfy any output constraints, and take the directions from the spec.
`Campaign` fills the spec in; outside a campaign, `abbot.supervision.bind(rule,
spec)` does.
- **`target_reached(value)`** stops once a run reaches `value`: at or above it for
  a maximized objective, at or below for a minimized one.
  `target_reached({"yield": 0.9, "purity": 0.95})` needs one run to reach every
  named value, for any number of objectives.
- **`no_improvement(patience, min_delta=0.0)`** stops when the best value hasn't
  improved by more than `min_delta` over the last `patience` runs (seeds count).
  One objective only; for several, use `acquisition_monitor`.
- **Noise:** a single noisy run can cross a target, or count as an improvement, by
  luck. Leave a margin, or set `min_delta` to about the noise level.
- **Floors and combinations:** see [Supervisors](#supervisors-faults-and-stops).

**`campaign.check()`** asks whether the model is a fair picture of the data, and
answers in plain words: a summary line per output, then warnings and notes. It
reuses the cached fit, so it costs one fit at most.
- **Leave-one-out fit:** each run predicted from all the others, with the fitted
  settings held fixed (exact for a Gaussian process, no refits). The report gives
  an R² per output and flags runs more than 3 standard deviations from their
  prediction: a fault that slipped through, an outlier, or a sharp feature.
  `fit.z[step]` holds each run's residual; positive means it came out higher than
  predicted.
- **Noise:** the share of each output's variation the model reads as noise. Above
  half, the model explains little.
- **Lengthscales,** as a fraction of each input's range (on a log scale for `log=True`
  inputs). Below 5%, the fit may be chasing noise. Very long, and much longer than
  the output's shortest: the output hasn't shown a dependence on that input.
- **Runs vs. inputs:** fewer clean runs than inputs leaves the model guessing.
  With 15 or more inputs and fewer than 10 runs per input, a note points to TuRBO
  (`GestGeneratorPolicy`) and neural-network surrogates (`abbot.nn`).
- **Coverage:** the fit checks read any BoTorch exact GP (the builtin constructors,
  model lists, categorical and source-aware GPs). For other models only the run
  counts apply.
- **Other entry points:** `report.ok` is `True` when there are no warnings.
  `abbot.diagnostics.check(history, spec, model)` runs the same checks on any
  fitted model.

## Plots

`abbot.plots` draws a campaign with matplotlib (`pip install matplotlib`; the
`mcp` extra includes it). Each function returns a `Figure`; save it with
`fig.savefig("model.png")`.

```python
from abbot import plots

plots.model(campaign)                                     # what the model predicts
plots.model(campaign, output="cond", variables=["temp", "time"], at={"substrate": "sapphire"})
plots.progress(campaign)
plots.check(campaign)
```

- **`model(campaign, output=, variables=, at=)`** shows the model's mean with a
  95% band, the runs, the latest run and the outstanding designs. It marks the
  goal: a band or threshold on the output axis, and the stretches the model
  currently puts in the goal region. Output limits (`min_val` / `max_val`) show as
  lines.
  - One variable: one panel per output.
  - Two: contours of the mean and its uncertainty, with the goal region outlined.
  - More: one slice per variable through the recommended design (`at=` overrides
    some of it); runs at other settings are drawn faded. Name two `variables` for
    a contour slice instead.
  - Labeled categories show one point per label. Log-scaled variables get a log
    axis. Sources are held at the target.
  - The outputs shown by default are the ones the goal reads, else the objectives
    plus any output with limits.
  - With several variables, a goal that ranks designs (top-k, percentile) can't be
    shaded on a slice; band and level goals are.
- **`progress(campaign)`**: each run and the best so far (one objective), the
  dominated hypervolume (several), or each run's goal outputs against the goal (a
  goal and no objective).
- **`check(campaign)`**: each run's leave-one-out error in standard deviations
  with the ±2σ band and the ±3σ outlier lines, per output: the numbers behind
  `campaign.check()`.

## Outstanding candidates

`suggest(n)` returns `n` `Candidate`s: `{variable name: value}` dicts with an
`.id` (`"c0000"`, `"c0001"`, …). Each stays **outstanding** until it is closed, and
calling `suggest` again adds to the outstanding set rather than replacing it — so
a lab can have several vials, or a cluster several jobs, in flight at once.

| Close it with | Effect |
| --- | --- |
| `ingest(result, id=c.id)` | record the measured outputs (`ids=[...]` for several; with neither, one result per outstanding candidate, oldest first) |
| `fail(c.id, error)` | faulted record carrying `error`, retried up to `max_retries`, then halt |
| `cancel(c.id)` | withdraw it; nothing recorded, no retry |
| `record(x, y)` | if `x` exactly equals an outstanding design, closes it; otherwise records a new design |

`outstanding()` lists them, oldest first; `state().pending` / `.pending_ids` carry
the same in JSON.

**An output a run didn't measure.** Give it as `None`:
`ingest({"yield": 0.82, "purity": None}, id=c.id)`, or `None` in a list in
`spec.outputs` order. Every output must still be named, so a misspelled or forgotten
name raises instead of passing for a missing value; a result with nothing measured
is refused (report that run with `fail`). The run is recorded as usual (not a fault,
not retried) with NaN for the missing output, and `state()` reports it as `None`.
- **Models:** each output's model trains on the runs that measured it
  (`ModelListConstructor`, the default for several outputs; correlated outputs;
  sources; the ensemble). `SingleTaskGPConstructor` over several outputs uses the
  runs that measured them all. Until some run measures an output, there's nothing
  to fit it on, and the fit says so (by default the campaign takes a random design
  that step, as for any failed fit). A custom `ModelConstructor` sets
  `handles_missing = True` once it handles NaN in `Y` (`abbot.model.measured(X, Y,
  Yvar, j)` gives one output's runs); otherwise a campaign with a gap says so
  instead of fitting on NaN.
- **Decisions:** the best run so far, the observed front and `recommend` without a
  model skip runs missing an objective or an output a constraint uses. A run missing
  an output no constraint uses still counts. With a model, every design is scored
  by the model either way.
- **Filling it in later:** `campaign.correct(c.id, {"purity": 0.91})`.
- **CSV:** an empty cell, both ways. **UI:** leave the box empty; the
  notification names what wasn't measured. **Agent:** `null` in `report_result`.

**Correcting a recorded value.** `campaign.correct(run, outputs, reason=None)`
fixes a run already recorded (a value typed or read wrong). `run` is its id or its
index in the history; `outputs` is every output, or a `{name: value}` dict of only
the ones to change (`None`: not measured). The replaced values stay on the record
(`Record.corrections`: the old outputs, when, and `reason`), the change is saved
with the store, and the model refits on its next use. Only runs that counted can be
corrected: fault checks and stop rules aren't re-run, so a failed run stays failed. Every `Record` stores the `id` it closed. `step` runs the oldest
outstanding candidate before suggesting a new one.

**Proposals avoid work in flight.** When the policy proposes, it receives every
outstanding design (plus retries and seeds issued in the same call) as `pending`
`(k, d)`. `SimpleBO` / `ParetoBO` pass it to BoTorch as `X_pending`;
`UncertaintySampling` and `BAXPolicy` use `condition_on_pending(model, pending)`, a
kriging believer that conditions the model on the pending designs at its own mean
(mean unchanged, variance shrunk nearby). `BAXPolicy` also never re-proposes a
grid point that is measured or pending. A model that can't be conditioned (e.g. an
ensemble) is used as is, with a log line. A custom policy should accept
`pending=`; one that doesn't still works, with a warning that it may propose
duplicates.

**Resume is exact.** With a `DataStore`, outstanding candidates, queued retries,
unissued seeds and the id counter are written to `<root>/queue.json` after every
change. A `Campaign` built on the same store picks them up (ids included), and
`seed()` is ignored on resume.

**Resume refuses a different problem.** The store keeps `fingerprint.json`: the
spec, plus anything passed as `Campaign(..., fingerprint={...})` (config keys that
define "the same problem"). Resuming with a different one raises
`ResumeMismatchError` naming the changed keys; `allow_resume_mismatch=True` keeps
the old steps as valid history and records the new fingerprint.

## Column contract

**Designs are named.** `Campaign.suggest` returns, and `Experiment.run` receives, a
`{variable name: value}` dict in `spec.variable_names` order (`Campaign.record`
accepts one too). An experiment written against vectors — a vectorized simulator —
wraps in `TensorExperiment(exp)`, which hands `run` the `(d,)` tensor in the same
order (double, or `dtype=`).

`evaluate` / `Experiment.run` / `Campaign.ingest` / `Campaign.record` all speak
**raw physical units**: one value per output in `spec.outputs` order, or a
`{output name: value}` dict (any order; missing or unknown names are an error). The engine is *maximize-canonical*: it
applies `spec.output_signs()` internally so the surrogate always sees a
"bigger-is-better" space — you never pre-negate a `MINIMIZE` output. `History.outputs`
is `(n, n_outputs)` in the same order.

The two load-bearing conversions live on the spec so callers never re-assemble the
index/sign rule: `spec.objective_view(Y_raw)` selects the objective columns and
flips them to canonical (a `TARGET` column becomes `-|y - target|`;
`spec.objective_scores` does the same for canonical model outputs); `spec.to_raw(canonical)` flips a canonical quantity back to
physical units (per output). Prefer these over hand-writing
`Y[:, objective_indices()] * objective_signs()`.

**Per-point noise (optional).** `ingest(..., output_vars=)` / `record(...,
output_var=)` accept a per-output noise *variance* `(m,)` per candidate (e.g. from
replicate measurements), stored on `Record.output_var`. When *every* clean record
carries it, the loop threads it to the surrogate's `train_Yvar` (a heteroskedastic
fit); otherwise the model infers the noise level. Variance is sign-invariant, so it
is never flipped by the canonical convention.

**Timing.** Every record logs `issued_at` (when `suggest` handed it out) and
`finished_at`; under `step` also `started_at` around the experiment run, so
`duration` is the run time (ask/tell only knows when the result came back). Proposed
records also carry abbot's own time: `fit_seconds` (the fit of the model the
proposal used) and `acquisition_seconds` (computing the proposal; shared by the
picks of one batch). Times survive a resume.

**Cost and stopping (optional).** Every record carries a `cost`: what the caller
passed (`ingest(..., costs=)`, `record(..., cost=)`, `fail(..., cost=)`:
core-hours, money); under `step`, what the experiment's optional `cost(design)`
reports after the run (core-hours from a scheduler, since wall-clock would include
queueing); else the run time `step` measured (a batch's time split evenly; abbot's
own fit and acquisition time is never counted).
`CampaignState` reports `costs` and `cost_spent`. `SimpleBO(cost_model=...)` and
`ParetoBO(cost_model=...)` maximize log-acquisition minus log cost (improvement per
unit cost), refitting the model to the recorded costs each step. `CallableCost`
takes a known formula; `FittedCost(fn, params)` learns a formula's parameters from
the recorded costs (least squares on log cost), and `PowerLawCost` is a ready-made
one for run time that scales steeply with a size-like variable. A stop rule
(`Supervisor(stops=[...])`) marks the campaign done without a fault: `cost_cap(budget)` stops
once `cost_spent` reaches the budget, and `acquisition_monitor(threshold, window)`
once the policy's recent acquisition values (stored per record from its
`last_acquisition_value`) all fall below `threshold`. `target_reached` and
`no_improvement` stop on the measured values (see
[Diagnostics and stopping](#diagnostics-and-stopping)). `drive` ends normally on a
stop; ask/tell callers read `campaign.stopped` and may carry on.

**Source variables (fidelities or related systems).** `ProblemSpec(sources=[
Source(domain=IntegerDomain(name="atoms", lower=32, upper=512), target=256,
log=True)])` declares an input the experiment needs that isn't itself a design
choice: a fidelity knob (system size, mesh, convergence settings: ordered, cheaper
and less accurate toward one end) or a related system (two codes, simulation vs
experiment, an earlier catalyst's data as a warm start: an unordered
`EnumeratedDomain`, neither an approximation of the other).
Sources are inputs like any other: they follow the design variables in every design
vector, `suggest` hands them to the experiment in the design dict, and
`spec.variable_names` lists them (`spec.design_names` is the design-only view).
Sources are about *where* a measurement came from; for outputs that inform each
other, see [Correlated outputs](#correlated-outputs).
Declaring sources is enough to get multi-source BO (multi-fidelity BO when they're
ordered):
- `default_constructor` builds a `MultiSourceGPConstructor`. Ordered sources get
  BoTorch's `SingleTaskMultiFidelityGP`, each source mapped to [0, 1] with its
  accurate end at 1 (log-scaled for `log=True`). Its default linear-truncated kernel
  models a run as the accurate result plus a bias that vanishes at the accurate end
  and varies with the design. Its `power=1` (a whole number) is fixed, not learned
  as in BoTorch: the kernel is only valid for whole-number powers, and a learned
  fractional one gives negative variances; `linear_truncated=False, iteration="name"` instead
  uses an exponential-decay kernel for a source whose results settle toward a
  limit. One unordered source gets a `MultiTaskGP` (noise shared across sources
  unless `Yvar` is given). Ordered and unordered sources together aren't supported
  yet.
- `SimpleBO` chooses sources: multi-fidelity max-value entropy search, the
  information a run gives about the best value at the target, per unit of cost.
  Batches are built one pick at a time. The cost is `cost_model=` if given, else a
  `SourceCost` learned from the recorded costs: a power law per positive ordered
  source, an exponential per other ordered source, a factor per level of an
  unordered source. It ignores the design variables, and it predicts a flat cost
  until there are enough costed records (with a warning if no run has a cost).
  `policy.source_cost` is the cost model in use. `SimpleBO(choose_sources=False)`
  keeps proposals at the target.
- `BAXPolicy`'s InfoBAX (also SwitchBAX's InfoBAX fallback) chooses sources. The goal
  still runs at the target; each grid design is also scored at a ladder of source
  levels (`source_levels=5` per ordered source, spaced on the model's scale, plus
  the target; all values of an unordered source; or `{name: [values]}`), by the
  information a run there gives about the goal's target set, per unit of cost (the
  same default `SourceCost`). `proposal_set(spec)` is the grid at every level. US,
  MeanBAX, PS-BAX and SwitchBAX's MeanBAX phase propose at the target;
  `choose_sources=False` keeps InfoBAX there too.

Everything else works *at the target*:
- policies that don't choose sources (`ParetoBO`, `UncertaintySampling`, and the
  BAX strategies above) propose with the sources pinned at the target, and
  improvement is judged against the target;
- `recommend` scores each evaluated design at the target, counts a design run at
  several sources once (under its at-target record if any), and the observed
  fallback ranks only at-target runs; `result()` adds `run_at_target` and the
  model's `target_std`;
- default seeds are space-filling over every input, with two moved to the target.

`target` is a recommendation-time setting: it's left out of the resume fingerprint,
so it can change between runs. `ordered` defaults to yes for continuous / integer
sources and no for enumerated ones; an unordered source is enumerated, with
labels (`["dft", "xtb"]`, `target="dft"`) or whole numbers. `accurate="high"` (default) or `"low"` says which end of an
ordered source is more accurate (system size vs a tolerance), and `log=True` puts it
on a log scale for the model. The self-describing CSV, VOCS and the UI editor refuse
specs with sources; use the JSON spec.

**Swapping the surrogate.** The documented extension point is a custom
`ModelConstructor`: `build(X, Y, Yvar) -> botorch.Model`, with `provides_uq` set to
what the posterior actually supplies (`"calibrated_variance"` for a GP, `"samples"`
for an ensemble, `"point"` for a bare net — the loop enforces the match). A different
kernel, a fully-Bayesian GP, or a deep ensemble all slot in this way; see
`examples/custom_models.py`. For a neural network, `abbot.nn` does the wrapping (see
[Neural-network surrogates](#neural-network-surrogates-experimental));
`EnsembleConstructor` is a toy one. InfoBAX and SwitchBAX update the model on each
posterior sample's values (`condition_on_observations`); a constructor whose models
can't sets `supports_conditioning = False`, and those two strategies refuse it. The GP constructors take
`kernel="default"` (BoTorch's choice) or `kernel="matern52"` (scaled ARD Matern-5/2,
what multibax's sklearn GPs used).

On a GPU campaign, `build` receives `X`, `Y` and `Yvar` on the campaign's device,
and the model it returns should live there too: make any tensor of your own (bounds,
a mean's parameters, a kernel's indices) on `X.device`. See
[Fitting on a GPU](#fitting-on-a-gpu).

## Neural-network surrogates (experimental)

```python
import torch
from abbot.nn import NetEnsembleConstructor

def make_net(d_in, d_out):
    return torch.nn.Sequential(
        torch.nn.Linear(d_in, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, d_out),
    )

model = NetEnsembleConstructor(make_net, n_members=5, bounds=spec.bounds_tensor())
campaign = Campaign(spec, BAXPolicy(goal, "InfoBAX"), model)
```

You write the network; `abbot.nn` does the rest. To start, run
`examples/06_neural_surrogates.ipynb`. `make_net(d_in, d_out)` returns a
`torch.nn.Module` from a batch of inputs `(N, d_in)` to `(N, d_out)`; abbot converts
it to float64, moves it to the campaign's device, and:

- **scales the inputs** to the unit box given by `bounds` (else the training data's
  range at each fit), or hands the raw designs to your `featurize(X)` instead: for
  an index variable into a table of structures, say, it returns the network's input
  (a tensor, a batch of graphs). `d_in` is then the number of design columns, and
  your network takes whatever `featurize` returns;
- **standardizes each output** and trains on the runs that measured it (a gap is
  left out of the loss);
- **trains** `epochs` from fresh weights, and later fits from the last fit's weights
  for `warm_epochs` (`None`: always fresh). The default trainer is full-batch Adam
  on the squared error (`lr=1e-2`, `weight_decay`, `batch_size`);
  `train=fn` replaces it (see [Your own training loop](#your-own-training-loop);
  `abbot.nn.adam(...)` builds the default);
- **estimates the measurement noise** as each output's mean squared residual, at
  least `min_noise` of its variance; `noise=` (a variance in output units, one per
  output) or per-run `Yvar` set it instead. InfoBAX's entropies include it.

Three ways to get uncertainty from the network:

| | Uncertainty from | Works with | InfoBAX updates by |
| --- | --- | --- | --- |
| `NetEnsembleConstructor(make_net, n_members=5)` | independently initialized copies | MeanBAX, PS-BAX, SwitchBAX, InfoBAX | fine-tuning |
| `MCDropoutConstructor(make_net, n_samples=32)` | dropout left on; needs `torch.nn.Dropout` layers | the same | fine-tuning |
| `DeepKernelConstructor(make_net, n_features=4)` | a GP on the network's features | every policy | exact (it's a GP) |
| `NetEnsembleConstructor(make_net, n_members=1)` | none: one network's prediction | MeanBAX | — |

- **One network, no uncertainty.** With `n_members=1`, MeanBAX runs the goal on
  the network's prediction and measures inside the predicted set, at random by
  default (`BAXPolicy(in_set=...)`, see [BAX details](#bax-details)); when the set
  has nothing new, it measures the design farthest from the runs so far. With
  nothing to say where the model is unsure, it explores less well than the
  ensemble.
- **A posterior sample is one function.** For an ensemble it's one member. For
  dropout it's one fixed mask, shared by every design it's evaluated at.
  `torch.nn.Dropout` draws a fresh mask for every row of a batch, and fixing the
  random seed doesn't change that: it makes a run repeatable, but a design's value
  still depends on where it sits in the batch and what else is in it. A "sample"
  drawn that way is close to independent noise at each design, and the goal (and
  InfoBAX's fantasy values) would run on it. abbot applies one mask per layer
  instead, over the layer's last dimension: the features for fully connected and
  graph networks (`(N, features)`, `(atoms, features)`). For a convolutional layer
  `(N, C, H, W)` that's the width, not the channels, so such a network's masks
  aren't the usual channel dropout.
- **Dropout's spread has a floor.** The dropout rate is fixed, so the spread
  doesn't shrink fully where there's data (a known limit of MC dropout as a
  posterior; Osband, 2016). In a check with data on half of one input, dropout's
  spread was 7–8× larger away from the data, against 44× for an ensemble, and
  near the data about ten times the ensemble's. InfoBAX scores a design by how
  much a run would shrink the uncertainty, so this floor compresses its signal:
  on FeCoNi, InfoBAX with dropout did worst of all the pairings we tried, and
  MeanBAX with dropout better. For InfoBAX, prefer the ensemble; dropout is the
  cheap option for MeanBAX or PS-BAX, or for a network too big to train several
  copies of, and its rate is worth tuning.
- **InfoBAX by fine-tuning.** InfoBAX asks how much a run would tell about the
  target set: the entropy at each design now, minus its average after the model is
  updated on one posterior sample's values at that sample's target set. A GP does
  the update exactly. An ensemble or dropout model fine-tunes a copy on the data
  plus those values for `refit_epochs` (default 100), as
  nn-bax does. Fine-tuning on the same data
  for longer changes the spread by itself (members keep converging), so by default
  the "now" entropy comes from a matching fine-tune on the data alone
  (`control=True`, one extra fine-tune per proposal); `control=False` uses the
  model as it is, nn-bax's version. The samples are the ensemble's members (or
  dropout masks), the first `n_posterior_samples` of them: each is one fine-tune,
  so a proposal costs `n_members + 1` of them. A batch (`n > 1`) fine-tunes once
  more per pick, on the earlier picks at the model's mean.
- **Fine-tuning is an approximate update.** Fine-tuned on one sample's values,
  the other members usually move toward that sample, narrowing the spread there,
  but not always: in our checks, about one time in five the spread at those designs
  came out wider than after the matching fine-tune on the data alone.
  `refit_epochs` trades this off against time.
- **The entropies are Gaussian,** from each design's predicted variance. Exact for
  a GP; for an ensemble or dropout, it treats the spread of a handful of samples
  as Gaussian. With 5 members the variance itself is noisy; split predictions
  (two groups of members) read as more uncertain than they are.
- **US and the BO policies read the uncertainty as calibrated.** With the ensemble
  and dropout models they run, ranking by the spread across samples, and warn
  when the campaign is set up: that spread isn't calibrated (with few members it's
  often too narrow), so `check()` or a held-out run is worth a look. The deep
  kernel is a GP and works with all of them without a warning; with few runs its network can overfit, which
  shows as overconfidence. Keep it small, or use `weight_decay`.
- **Bringing your own algorithm:** any function from the predicted values on the
  candidates to the indices it selects is a goal (`FunctionGoal(lambda f, X:
  my_algorithm(f))`). The designs are a grid over the spec's ranges, or your own
  set (`candidates=`, with `ProblemSpec.from_candidates`; see
  [BAX details](#bax-details)). The notebook has a worked
  example. The goal sees values on a fixed candidate set only; an algorithm that
  queries the function at points of its own choosing (an optimizer's path) needs
  continuous BAX, not built yet.
- **Pretrained weights:** members started from the same weights and trained full
  batch stay identical, with no spread. `NetEnsembleConstructor` warns when its
  members agree everywhere; give each a different random part (a fresh head), or
  use `batch_size=`.
- **Memory and precision.** Predictions go through the network `chunk_size`
  designs at a time (default 4096). abbot converts the network to float64: fine
  on a CPU and for small networks, but most consumer GPUs run float64 many times
  slower than float32, so a large network would be slow. Training in float32
  inside the wrapper is a possible addition.
- **Defaults are starting points.** They were checked only on two-input problems
  with up to about a hundred runs. Your network, its
  training and `refit_epochs` are yours to tune; that's the point of bringing your
  own.

### Your own training loop

`NetEnsembleConstructor` and `MCDropoutConstructor` take `train=fn`, which replaces
the default trainer:

```python
def train(net, X, Y, epochs):
    """Fit net in place; return nothing."""
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    seen = ~Y.isnan()                                   # outputs a run didn't measure
    net.train()
    for _ in range(epochs):
        for rows in torch.randperm(len(X), device=X.device).split(32):
            opt.zero_grad()
            loss = my_loss(net(X[rows])[seen[rows]], Y[rows][seen[rows]])
            loss.backward()
            opt.step()

model = NetEnsembleConstructor(make_net, train=train, bounds=spec.bounds_tensor())
```

**What it gets:**

- `net`: abbot's wrapper around your network. It takes raw designs and does the
  input scaling (or your `featurize`) and the chunking, so call `net(X)`.
  `net.parameters()` are your network's; your own module is `net.net`.
- `X`: the training designs `(n, d)`, raw, float64, on the campaign's device.
- `Y`: the outputs, standardized per output, `(n, outputs)`, with NaN where a run
  didn't measure an output. Mask those in the loss, or it's NaN. `net(X)`
  predicts in the same standardized units.
- `epochs`: how long to train. abbot passes `epochs` for a fit from fresh
  weights, `warm_epochs` for a later fit starting from the last weights, and
  `refit_epochs` for InfoBAX's fine-tunes. Use it: a loop that ignores it makes
  every fine-tune cost a full fit, and its control fine-tune no longer matches
  the others.

**When it's called:**

- Once per member at every fit (once in all for dropout).
- For InfoBAX (and SwitchBAX when it switches), on copies, every proposal: once
  per member for each posterior sample's fine-tune on the data plus that sample's
  values, and once more per member for the control. A slow loop multiplies
  there; MeanBAX and PS-BAX only train at each fit.
- For a batch (`n > 1`), once more per member for each pick after the first.

**Keep to:**

- Train in place. Don't replace, wrap, or convert the module: it stays float64
  on the campaign's device.
- Nothing carries over between calls except the weights (the warm start). Make the
  optimizer inside the call.
- For early stopping on held-out runs, split them from `X` and `Y` yourself.
- Setting `net.train()` is fine: abbot switches to eval to predict, and applies
  dropout's sampling masks itself.

`DeepKernelConstructor` has no `train=`: it trains the network and the GP
together on the GP's marginal likelihood with Adam (`epochs`, `lr`,
`weight_decay`). A `train=` for it, and telling the loop which kind of call it is
(fit, warm start, fine-tune), are possible additions.

## Fitting on a GPU

```python
campaign = Campaign(spec, device="cuda")   # or "cuda:1", a torch.device; run_campaign(..., device=)
```

`device="cuda"` fits the model and runs the policy on an NVIDIA GPU, in float64 as
on the CPU. The default, `device=None`, is the CPU: it needs no CUDA build, and
for a few dozen runs it is as fast. The GPU pays off from a few hundred runs, and
most for BAX: on our test machine (an RTX 2080 Ti against two cores of a Xeon Gold
5118), one fit and one proposal took about the same time either way at 50 runs with
`SimpleBO`, 4.5× less on the GPU at 1000 runs, and about 10× less for InfoBAX over
10,000 candidates at any number of runs (`benchmarks/gpu_timing.py`). A CPU with
more cores narrows the gap; a GPU built for float64 (A100, H100) widens it. It
needs a CUDA build of torch (see the README's [Local setup](../README.md#local-setup)):
without CUDA, `Campaign(device="cuda")` raises a `ValueError` saying so, before
anything runs. CUDA only: abbot fits in float64, which Apple's MPS doesn't support.

Only the model and the policy are on the device:

- The training data go to the device before the fit, and the model stays there;
  `abbot.model.model_device(model)` says where a model is.
- The policy gets the pending designs on the model's device and works there. BAX
  builds its candidate grid on the CPU (`candidate_grid` returns that one) and
  keeps a copy on the device; the optimizers search on the acquisition's device.
  The policy's picks come back to the CPU before the campaign records them.
- `History`, `Record`, the store's files, `Candidate`s, `CampaignState`, the
  experiment and the UI stay on the CPU. A store written by a GPU campaign reopens
  on any machine, and a CPU campaign carries it on.
- What reads `current_model()` (`recommend`, `result`, `abbot.analysis`,
  `abbot.plots`, the UI's figures, `check()`) sends its designs to the model's
  device and gets its answers back on the CPU.
- The bad-region classifier is fitted on the same device; `Usability` answers on
  the device of the designs it's given.

The device belongs to the machine, not the campaign, so it isn't saved with the
store or in `campaign.json`: pass it again when you rebuild the campaign. The web
UI and the MCP server take it for the whole process: `python -m abbot.ui --device
cuda`, `abbot-mcp --device cuda`, or `ABBOT_DEVICE=cuda` for either (and
`abbot.ui.serve(device=)`, `Workspace(root, device=)`). Every campaign they create
or open then fits there; a campaign passed to `serve()` keeps its own. A device
torch can't use stops them at launch, with the reason.

Your own code on a GPU campaign:

- A `ModelConstructor` gets its data on the device (see above). One that builds on
  the CPU anyway still works: the policy follows the model, so that campaign runs
  on the CPU.
- A `Policy` should work on its model's device (`model_device(model)`); it may
  return its picks there, and the campaign moves them to the CPU.
- Functions abbot calls on designs inside a fit or a proposal get them on the
  device: `prior_mean` functions, cost models, `BAXPolicy(noise_at=)`, goals (a
  `FunctionGoal`'s function, your own `Goal`). Write them in torch (no `.numpy()`,
  which fails on a GPU tensor), and make new tensors on the input's device. A
  function that must use NumPy can call `.cpu()` first and return
  `torch.as_tensor(result, device=X.device)`.
- `GestGeneratorPolicy` (Xopt's generators) brings its own model and runs on the
  CPU whatever the device.

## Defaults

Only a spec (and, for `run_campaign`, an experiment) is required. Omitted pieces
are derived from the spec:

| Omitted | Default |
| --- | --- |
| `policy` | `default_policy(spec)`: `SimpleBO` for 1 objective, `ParetoBO` for 2+, with the optimizer the inputs support (`DiscreteArgmax` if all enumerated, else `Continuous`). No objectives (all `OBSERVE`) raises — pass a policy. |
| `model_constructor` | `default_constructor(spec)` (`correlated=True` for [correlated outputs](#correlated-outputs)): `MultiSourceGPConstructor` when the spec has sources, else `SingleTaskGPConstructor` for 1 output and `ModelListConstructor` otherwise, normalized to the spec bounds, with a log scale for `log=True` variables and a categorical kernel for labeled ones. |
| `initial_designs` (`Campaign`, `run_campaign`) | `default_initial_designs(spec)`: `max(2d + 1, 2m)` scrambled-Sobol points that respect enumerated values and domain constraints, two of them moved to the target when the spec has sources. None with travel limits (see [Travel limits](#travel-limits)). `Campaign` queues them on its first `suggest`, unless the history isn't empty (a resume, or data you `record` first) or you `seed` your own; an empty tensor gives a cold start (random probes until a model can be fitted). Ignored on resume. |
| `evaluate` (`Campaign.step`, `drive`, `run_campaign`) | none — the experiment returns the outputs directly. |

The function names and signatures are Stable; the specific choices they make
(e.g. the seed count) may improve between minor versions. Pass the argument
explicitly if you need it pinned.

## BAX details

- **The strategies.** `BAXPolicy(goal, strategy=...)`. All but US aim at the
  goal's target set; they differ in what they spend runs on:
  - **Measuring inside the current best guess of the set:** most runs are designs
    that meet the goal, though parts of the set may go unfound.
    - `"SwitchBAX"` (the default) measures inside the target set the posterior mean
      gives, as long as there's something new there, and switches to InfoBAX when
      there isn't (the set is empty, or all measured or in flight).
    - `"MeanBAX"` is the same, falling back to US instead of InfoBAX.
  - **Pinning down the set:** runs go where the model is unsure of the set, at its
    edges and in parts not found yet. A fuller picture of the set, with fewer runs
    inside it.
    - `"PSBAX"` (posterior-sampling BAX, Cheng et al. 2024) runs the goal on one
      joint posterior draw instead of the mean, a fresh draw per pick, and
      measures the most uncertain design in that draw's set (US when it's empty or
      all measured). Draws disagree where the model is unsure of the set, so it
      looks there; it costs a few times MeanBAX's proposal, far less than InfoBAX's.
    - `"InfoBAX"` measures where a run tells most about the target set (expected
      information gain over `n_posterior_samples` draws, each conditioned on). By
      far the costliest; with sources, it also chooses the source.
  - `"US"` ignores the goal and measures wherever the model is least sure: a
    baseline.
  - On a toy with the target in three separate basins (30 runs): SwitchBAX put 19
    of 30 runs in the target and its estimate covered about half the set; PS-BAX
    12 runs and 83% of it; InfoBAX 8 runs and 91%, at ~18× PS-BAX's time per
    proposal.
- **InfoBAX measures information about a noisy measurement.** Both entropy terms
  include the measurement noise at each candidate: the model's own (learned, or
  the mean per-point `Yvar`), or `BAXPolicy(noise_at=fn)` with `fn(X) -> (N, m)`
  variances in raw output units. The hallucinated target values are conditioned
  on with hyperparameters fixed and only a 1e-6 numerical jitter, since they are
  function values, not measurements.
- **US / MeanBAX / PS-BAX compare outputs in relative units:** each output's posterior std
  is divided by its observed spread before averaging, so units don't decide.
- **A fixed set of designs.** By default BAX searches a grid over the spec's
  ranges (`n_candidates`). When only certain designs exist (the compositions on a
  wafer, a list of structures), pass them as `candidates=` (one row per design, in
  the spec's units and input order) and build the spec from them:

  ```python
  spec = ProblemSpec.from_candidates(library, names=["c1", "c2"],
                                     outputs=[OutputSpec(name="y", direction="OBSERVE")])
  policy = BAXPolicy(goal, "InfoBAX", candidates=library)
  ```

  `from_candidates` takes each input's range from its column (whole numbers as an
  integer input) from a tensor with `names=`, a `{name: values}` mapping or a
  pandas DataFrame. The campaign's starting runs come from the candidates, spread
  out by farthest-point selection (`BAXPolicy.initial_designs`), so every run is
  one you can make; `initial_designs=` still overrides. Candidates outside the
  spec's ranges are refused when the campaign is set up, naming the column.
- **Which design inside the target set.** MeanBAX, SwitchBAX (while measuring
  inside its set) and PS-BAX pick by `BAXPolicy(in_set=...)`: `"uncertainty"` (the
  most uncertain design, the default), `"random"`, `"farthest"` (the design
  farthest from the runs so far, measured or in flight, in the unit box), or your
  own `fn(X_set, taken, uncertainty) -> scores`, the highest picked (`taken` is
  `None` before any run). A model with no uncertainty (a single network,
  `NetEnsembleConstructor(make_net, n_members=1)`) defaults to `"random"`, and
  where MeanBAX would fall back to US it measures the farthest design instead.
- **A design isn't proposed twice by default.** Grid points already measured, or in
  flight, are left out. `BAXPolicy(requery=True)` leaves out only those in flight,
  so a noisy measurement can be repeated where it matters most (US and InfoBAX
  value a repeat by the noise it leaves; MeanBAX still moves on once its target
  set is all measured).

## Continuous BAX (experimental)

By default BAX works on a grid: the goal picks designs from a few thousand points,
and the proposal is the best of them. With `BAXPolicy(..., propose="continuous")`
neither is limited to a grid:

- **The goal can be an algorithm that runs on a function.** Each posterior sample
  is a function you can evaluate at any design: an ensemble's members
  (`abbot.nn`), or pathwise samples of a GP (BoTorch's Matheron paths). An
  `AlgorithmGoal(fn)` gets one, `fn(f, space)`, and returns the designs it finds,
  anywhere in the space. A goal that works on a grid still works: it runs on the
  grid plus every design measured or in flight.
- **Proposals are searched over the space.** InfoBAX's information gain, and US's
  uncertainty, are smooth functions of the design once the samples are drawn, so
  they are maximized by a gradient search from the best ten designs of the grid.
  MeanBAX, SwitchBAX and PS-BAX propose from the designs the goal returns (by
  `in_set`).

```python
from abbot import BAXPolicy, NearMinimum

def value(Y):  # raw outputs (n, 2) -> n numbers
    return Y[:, 0] + Y[:, 1]

def allowed(X):  # (n, 2) designs -> n booleans, True where a design may be run
    return X[:, 0] + X[:, 1] <= 1.2

policy = BAXPolicy(NearMinimum(value, rel_tol=0.01), "SwitchBAX",
                   propose="continuous", region=allowed, min_spacing=0.01)
```

- **`NearMinimum(value, rel_tol=0.01)`** is the designs whose `value` (a function
  of the raw outputs) is within `rel_tol` of its minimum. On a grid it selects grid
  designs, as a `FunctionGoal` would. On a function it minimizes `value` from the
  best `n_starts` of `n_samples` designs and returns the minima within the
  tolerance, with the drawn designs within it.
- **Your own algorithm.** Write it as `fn(f, space)`, as if `f` were your
  experiment: `f(X)` gives the outputs at designs `X`, and `fn` returns the designs
  your algorithm finds. Wrap it as `AlgorithmGoal(fn)`. abbot runs it once per
  posterior sample, passing that sample as `f`.

  ```python
  def near_best(f, space):
      X, v = space.minimize(lambda X: value(f(X)))   # the lowest value, from several starts
      return X[v <= v[0] + 0.01 * v[0].abs()]       # every start that ended within 1%

  policy = BAXPolicy(AlgorithmGoal(near_best), "SwitchBAX", propose="continuous")
  ```

  - `f(X)`: `(n, d)` designs in, `(n, m)` outputs out, in raw units with columns
    in `spec.outputs` order. You can differentiate through it.
  - `space` keeps your algorithm in bounds: `space.sample(n)` draws designs and
    `space.minimize(g)` minimizes a function of the design (returning
    `(X, values)`, best first), both inside the ranges and the `region`.
    `space.contains(X)` checks designs.
  - Return the whole answer, a `(k, d)` tensor or array: every near-best design,
    or points along a boundary, not one summary point. That set is what InfoBAX
    learns about.
  - With output constraints, designs predicted to break them are dropped from what
    you return. Your algorithm itself sees every design.
- **`region=`, a known region.** A function of an `(n, d)` tensor of designs
  returning `n` booleans (a tensor, array or list), True where a design may be
  run: a stability map, a reachable set, anything cheap to compute. Every
  proposal, every design the goal returns, and the default starting runs stay
  inside it, and so do the campaign's random draws (before a model exists, or
  after a numerical error). It also works with `propose="grid"`, where it filters
  the grid. The region is a function, so it lives on the policy and isn't saved
  with the campaign: pass it again when you resume. Starting runs you pass
  yourself aren't checked against it.
- **`min_spacing=0.01`.** MeanBAX, SwitchBAX and PS-BAX skip designs within this
  distance (in the unit box) of one measured or in flight, the continuous version
  of not proposing a design twice. When everything the goal returns is that close,
  they fall back as on the grid (MeanBAX and PS-BAX to US, SwitchBAX to InfoBAX).
  With `requery=True` only designs in flight count. InfoBAX and US have no such
  rule: near a measured design the information to gain is already small.
  The right value depends on the problem: roughly how close two settings can be
  before they're the same experiment, given how precisely you can set the inputs
  and how noisy the measurements are. It's one distance across all inputs, each
  scaled by its range, so 0.01 is 1% of every input's range (in one dimension;
  the distance combines all of them).
- **What it costs.** A proposal draws the samples and runs the goal on each, as on
  the grid, then runs ten gradient searches. On a two-input problem with three
  outputs, an InfoBAX proposal took under a second with a GP and about three
  seconds with a ten-member ensemble of small networks.
- **Pathwise samples are an approximation.** Their prior part uses random Fourier
  features, which are less accurate with many inputs or short lengthscales.
  Ensembles need no approximation: each member is already a function.
- **Not yet:** sources; integer or enumerated inputs; samples from the deep-kernel
  model (MeanBAX works, InfoBAX and PS-BAX refuse); a design library
  (`candidates=`), which stays on the grid. The grid that grid goals run on, and
  that the search starts from, is still `n_candidates` Sobol designs drawn once.

## Failure behavior

- **Misconfiguration fails loud.** A policy that can't serve the spec (e.g.
  `ParetoBO` on a single-objective spec, too many enumerated combinations to
  enumerate, a model whose uncertainty is too weak for the policy) raises immediately — it
  will not silently do something else. One pairing warns instead: a model with
  posterior samples (an ensemble) and a policy that wants calibrated variance
  (US, `SimpleBO`, `ParetoBO`) run, ranking by the samples' spread. The UQ guardrail reads the capability off
  the actual `ModelConstructor` (`provides_uq`), so it can't be bypassed by a
  mismatched argument — `Campaign` has no `model_uq` parameter.
- **Experiment errors retry, then halt.** If `experiment.run` raises inside
  `Campaign.step` / `run_campaign`, the shot is persisted as a faulted `Record`
  (`fault=True`, `outputs=None`, `error="<Type>: <message>"`) and the same candidate
  is retried up to `max_retries` times (default 1); after that the campaign halts
  on that design and `run_campaign` raises `PersistentFaultError` ("fix the cause
  and rerun to resume"; the rerun retries the design). Otherwise
  `campaign.resolve(...)` answers the halt, which is saved with the store; `on_persistent_fault="continue"` skips
  the design and spends the rest of the budget. Shots a fault check rejects go
  the same way. See [Faults and bad regions](#faults-and-bad-regions).
  The budget (`len(initial_designs) + n_shots`) is a total that every record
  counts against, failures and retries included, so the rerun finishes the
  remainder. Errors from `evaluate` propagate unchanged — they are analysis bugs,
  and re-running the experiment would not fix them.
- **Pre-run check.** `Campaign(..., pre_run=check)` / `run_campaign(..., pre_run=)`
  calls `check(candidate_dict)` before each `step` runs the experiment. Return
  `None` to proceed or a reason string to block: the campaign halts with that
  reason and the candidate is left outstanding (in `state().pending`), not run. Use it
  for safety interlocks; soft feasibility rules belong in the spec's constraints.
- **Synchronous batches.** `Campaign.step(experiment, evaluate=None, n=k)` runs `k`
  designs per step; `run_campaign(..., batch_size=k)` / `drive(..., batch_size=k)`
  step that way, shrinking the last batch so the budget (still counted in designs)
  isn't overshot. A `BatchExperiment` gets every step in one `run_batch(designs)`
  call, batches of one included (`TensorExperiment` forwards it); an `Experiment`
  gets `run` once per design. A slot of `run_batch`'s result that is an
  exception fails just that design; `run_batch` raising fails the whole batch.
  Failed designs retry as above, the batch's other results are recorded, and
  `pre_run` must pass every design before any runs. `on_step` hooks fire once per
  step, after the whole batch is recorded. Picks within a batch are
  pending-aware (BO: joint q-batch; BAX / US: greedy kriging believer).
- **Transient numerical hiccups self-heal (by default).** A one-off failed fit or
  acquisition mid-run falls back to a single random probe and records a message on
  `Campaign.last_warning` (surfaced as a toast in the UI); the next step retries
  normally. Unattended runs survive blips without going silently wrong. This is
  `on_model_error="probe"`, the default. Code that would rather stop than spend a
  run on a random design can opt in to `Campaign(on_model_error="raise")`.
- **Hooks don't stop the campaign (by default).** An `on_step` hook that raises is
  logged and the campaign carries on (`hook_errors="log"`, the default). Opt in to
  `Campaign(hook_errors="raise")` to have it raised, after the result is recorded
  and saved. While any hook is registered, every result costs a model
  fit and a recommendation (the hook is handed both); without hooks the campaign
  fits only when it proposes.

## Deprecation policy (pre-1.0)

- `abbot` is `0.4.0a1` — pre-release. The **Stable** tier above is the compatibility
  promise; **Provisional** may change on any release; **Private** has no promise.
- Soft-deprecated aliases (`ObjectiveSpec`, `objectives=`, `constraints=`,
  `InequalitySpec`, `_safe_fit`, `_ensure_grid`) are kept at least one minor version after a replacement ships.
- Breaking changes to Stable names happen only on a minor-version bump and are
  called out in the changelog.

## Planned, not yet built

Named here so you don't design around their absence as if permanent:
a feasibility stopping rule, a run-level JSON serializer including the SBI `aux` payload, a
`TARGET` objective direction, the full
`sbi`-backed benchmark, and a blop backend for Bluesky.

- **Correlated outputs with sources, and with prior means.** One model over
  outputs *and* sources, and a prior mean per output in the correlated model;
  see [Correlated outputs](#correlated-outputs).
- **More of continuous BAX.** Sources (a search per source level, divided by
  cost), integer and enumerated inputs, samples from the deep-kernel model, and a
  fresh grid for each proposal; see [Continuous BAX](#continuous-bax-experimental).
- **More models in `abbot.nn`: a random forest.** Each tree is one posterior
  sample (a BoTorch `EnsembleModel`), so the BAX strategies would work unchanged;
  InfoBAX would update it by refitting on the data plus the sample's values. Not
  for the BO policies (trees have no gradients to follow). Needs scikit-learn as
  an optional install.
- **Training an ensemble's members together.** Today `abbot.nn` trains, predicts
  with and fine-tunes the members one after another. Stacking them into one batched
  model (`torch.func`'s `stack_module_state` and `vmap`) would do each in one pass:
  much faster on a GPU. It would cover the default trainer, with the loop kept for
  a custom `train=` and for networks `vmap` can't take (BatchNorm, in-place
  operations).
- **PFN surrogates — a research model, same seam.** A custom `ModelConstructor`
  returning a botorch `Model`; built when a problem needs it, not speculatively.
  (Deep kernels are in `abbot.nn`.)
