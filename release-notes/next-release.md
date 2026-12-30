# Release notes for cobrapy x.y.z

## New features

- `add_loopless` and `flux_variability_analysis` now support a formulation based on metabolite potentials. Use `method="potentials"` and `loopless="potentials"`, respectively.
- Passing `flux_threshold` to `add_loopless` introduces a binary indicator for each direction of a constrained reaction. The minimum flux in that direction is `flux_threshold` times the indicator.
- `flux_variability_analysis` accepts `(reaction, direction)` pairs to compute individual bounds and `fraction_of_optimum=None` to leave the objective unconstrained. The new `abs_flux_clip` argument clips the reported bounds and can speed up loopless FVA.
- `find_blocked_reactions` accepts `loopless="fastSNP"` or `loopless="potentials"` to exclude fluxes that require internal cycles. It now reports blocked directions separately in `forward_blocked` and `reverse_blocked`. The result still behaves as a list of fully blocked reaction IDs. The `abs_flux_clip` argument controls clipping in the internal FVA calculation (default 0.1).
- `cobra.manipulation.clip_reaction_bounds` clips the lower and upper bounds of every reaction in a `Model` in place.

## Fixes

- Loopless FVA accounts for constraints that couple reactions outside a cycle to fluxes within it.
- `find_blocked_reactions` no longer imposes a zero bound on the model objective. It preserves the requested order of reaction IDs.
- The default search bound in `find_cyclic_reactions` is now 1e3 instead of 1e4 to improve numerical stability.

## Other

- `find_blocked_reactions` now lives in `cobra.flux_analysis.blocked`. Both previous import paths and the positional arguments of both analysis functions remain supported.

## Deprecated features

## Backwards incompatible changes

- With `loopless="fastSNP"`, `flux_variability_analysis` now uses loopless constraints to compute the reference optimum and the minimum total flux for `pfba_factor`. This can change the bounds and increase run time.
- FVA and blocked reaction analysis now raise an `OptimizationError` if a requested bound cannot be determined, including `Infeasible` when the constraints admit no solution.
