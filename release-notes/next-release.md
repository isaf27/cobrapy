# Release notes for cobrapy x.y.z

## New features

- You can now use the metabolite potentials formulation to exclude internal cycles. Set `method="potentials"` in `add_loopless` or `loopless="potentials"` in `flux_variability_analysis`.
- In `add_loopless`, use `flux_threshold` to set the minimum absolute flux for active reactions. Each constrained reaction then has a separate binary indicator for each direction.
- Flux variability analysis (FVA) can now compute just the minimum or maximum flux for a reaction. In `flux_variability_analysis`, add `(reaction, "minimum")` or `(reaction, "maximum")` to `reaction_list`.
- By default, `flux_variability_analysis` keeps the model objective at its optimum. Set `fraction_of_optimum=None` to allow any feasible objective value.
- The new `abs_flux_clip` parameter in `flux_variability_analysis` limits the reported flux range without changing the model. For example, `abs_flux_clip=0.1` clips `[-2, 5]` to `[-0.1, 0.1]`. FVA can save time by stopping each search at the limit.
- `find_blocked_reactions` can now exclude internal cycles. With `loopless="fastSNP"` or `loopless="potentials"`, it treats a direction as blocked if it can carry flux only in a cycle.
- `find_blocked_reactions` returns the IDs of reactions blocked in both directions. The new `forward_blocked` and `reverse_blocked` attributes list the IDs blocked in each direction.
- `find_blocked_reactions` now clips flux bounds to `[-0.1, 0.1]` by default (`abs_flux_clip=0.1`). `zero_cutoff` determines whether a direction is blocked.
- `cobra.manipulation.clip_reaction_bounds(model, max_bound)` limits each reaction bound to `[-max_bound, max_bound]`. It changes the model in place.

## Fixes

- With `loopless="fastSNP"`, `flux_variability_analysis` now excludes cycles when it sets limits on the objective (`fraction_of_optimum`) and total flux (`pfba_factor`).
- In loopless mode, `flux_variability_analysis` now checks whether removing a cycle could violate other constraints. This fixes incorrect flux bounds for reactions outside the cycle.
- `find_blocked_reactions` no longer sets a bound of zero on the model objective.
- `find_cyclic_reactions` now uses a default search bound of 1,000 instead of 10,000 to improve numerical stability.

## Other

- You can now import `find_blocked_reactions` from `cobra.flux_analysis.blocked`.

## Deprecated features

## Backwards incompatible changes

- With `loopless="fastSNP"`, `flux_variability_analysis` can now return different flux bounds and take longer for the same inputs.
- `flux_variability_analysis` and `find_blocked_reactions` now raise `OptimizationError` if the solver cannot compute a requested bound. If no flux distribution satisfies the constraints, they raise `Infeasible`, a subclass of `OptimizationError`.
