# Release notes for cobrapy x.y.z

## New features

- You can now use metabolite potentials to exclude internal cycles. Set `method="potentials"` in `add_loopless` or `loopless="potentials"` in `flux_variability_analysis`.
- In `add_loopless`, use `flux_threshold` to set the minimum absolute flux for active reactions. Each constrained reaction then has a separate binary indicator for each direction.
- Flux variability analysis (FVA) can now compute just one bound for a reaction. Pass `(reaction, "minimum")` or `(reaction, "maximum")` in `reaction_list`.
- Set `fraction_of_optimum=None` to run FVA without a bound on the original objective.
- `abs_flux_clip` can speed up FVA when you do not need exact flux bounds beyond a limit. For example, `abs_flux_clip=0.1` clips the reported bounds to `[-0.1, 0.1]`. `find_blocked_reactions` uses this setting by default.
- To exclude internal cycles when you search for blocked reactions, pass `loopless="fastSNP"` or `loopless="potentials"` to `find_blocked_reactions`.
- `find_blocked_reactions` now reports blocked directions separately in `forward_blocked` and `reverse_blocked`. The result still lists the IDs of reactions blocked in both directions.
- `cobra.manipulation.clip_reaction_bounds(model, max_bound)` limits all reaction bounds to `[-max_bound, max_bound]`. It changes the model in place.

## Fixes

- Loopless FVA now checks whether removing a cycle could violate other constraints. This fixes incorrect flux bounds for reactions outside the cycle.
- `find_blocked_reactions` no longer sets a bound of zero on the model objective. It now returns reaction IDs in the order you requested.
- To improve numerical stability, `find_cyclic_reactions` now uses a default search bound of 1,000 instead of 10,000.

## Other

- You can now import `find_blocked_reactions` from `cobra.flux_analysis.blocked`. Both previous import paths still work. `find_blocked_reactions` and `flux_variability_analysis` keep the same order for existing positional arguments.

## Deprecated features

## Backwards incompatible changes

- With `loopless="fastSNP"`, FVA now uses loopless constraints to compute the optimum for `fraction_of_optimum` and the minimum total flux for `pfba_factor`. This can change the reported bounds and increase run time.
- FVA and `find_blocked_reactions` now raise `OptimizationError` if the solver cannot compute a requested bound. If no flux distribution satisfies the constraints, they raise `Infeasible`, a subclass of `OptimizationError`.
