# Release notes for cobrapy x.y.z

## New features

- You can now use the metabolite potentials formulation to exclude internal cycles. Set `method="potentials"` in `add_loopless` or `loopless="potentials"` in `flux_variability_analysis`.
- In `add_loopless`, use `flux_threshold` to set the minimum absolute flux for active reactions. Each constrained reaction then has a separate binary indicator for each direction.
- Flux variability analysis (FVA) can now compute just the minimum or maximum flux for a reaction. In `flux_variability_analysis`, add `(reaction, "minimum")` or `(reaction, "maximum")` to `reaction_list`.
- Set `fraction_of_optimum=None` to run FVA without a bound on the original objective.
- `abs_flux_clip` can speed up FVA when you do not need exact flux bounds beyond a limit. For example, `abs_flux_clip=0.1` clips the reported bounds to `[-0.1, 0.1]`. `find_blocked_reactions` uses this setting by default.
- To exclude internal cycles when you search for blocked reactions, pass `loopless="fastSNP"` or `loopless="potentials"` to `find_blocked_reactions`.
- `find_blocked_reactions` now reports blocked directions separately in `forward_blocked` and `reverse_blocked`. The result lists the IDs of reactions blocked in both directions.
- `cobra.manipulation.clip_reaction_bounds(model, max_bound)` limits all reaction bounds to `[-max_bound, max_bound]`. It changes the model in place.

## Fixes

- With `loopless="fastSNP"`, `flux_variability_analysis` could use a solution with internal cycles to set a bound on the model objective or total flux. That bound could rule out all loopless solutions. The function now excludes internal cycles when it computes the optimal objective value for `fraction_of_optimum` and the minimum total flux for `pfba_factor`.
- Loopless FVA now checks whether removing a cycle could violate other constraints. This fixes incorrect flux bounds for reactions outside the cycle.
- `find_blocked_reactions` no longer sets a bound of zero on the model objective.
- To improve numerical stability, `find_cyclic_reactions` now uses a default search bound of 1,000 instead of 10,000.

## Other

- You can now import `find_blocked_reactions` from `cobra.flux_analysis.blocked`.

## Deprecated features

## Backwards incompatible changes

- With `loopless="fastSNP"`, FVA can now return different flux bounds and take longer for the same inputs.
- FVA and `find_blocked_reactions` now raise `OptimizationError` if the solver cannot compute a requested bound. If no flux distribution satisfies the constraints, they raise `Infeasible`, a subclass of `OptimizationError`.
