"""Provide variability based methods such as flux variability or gene essentiality."""

import logging
from functools import partial
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Set, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd
from optlang.symbolics import Basic, Zero, add

from ..core import Configuration, get_solution
from ..exceptions import OptimizationError
from ..util import ProcessPool, get_context
from ..util import solver as sutil
from .blocked import find_blocked_reactions  # noqa: F401
from .deletion import single_gene_deletion, single_reaction_deletion
from .find_cyclic_reactions import find_cyclic_reactions
from .loopless import loopless_fva_iter
from .loopless_fva import (
    ClippedFluxScreening,
    copy_with_loopless_constraints,
    fva_requires_loopless_for_all_directions,
    get_loopless_bound,
)


if TYPE_CHECKING:
    from cobra import Gene, Model, Reaction


logger = logging.getLogger(__name__)
configuration = Configuration()


def _set_cplex_objective_limit(model: "Model", sense: str, clip: float) -> bool:
    """Stop the primal simplex as soon as the flux reaches the requested clip."""
    if (
        sutil.interface_to_str(model.problem) != "cplex"
        or model.solver.configuration.lp_method != "primal"
    ):
        return False

    limits = model.solver.problem.parameters.simplex.limits
    context = get_context(model)
    # A worker process owns its copy. In the calling process restore both
    # limits before the next batch, even if an optimization fails.
    for parameter in (limits.upperobj, limits.lowerobj):
        if context is not None:
            context(partial(parameter.set, parameter.get()))
        parameter.reset()
    if sense == "max":
        limits.upperobj.set(clip)
    else:
        limits.lowerobj.set(-clip)
    return True


class _FVAWorker:
    """Optimize one direction for a batch of reactions on the same model."""

    def __init__(
        self,
        model: "Model",
        sense: str,
        cycle_free_flux: bool,
        abs_flux_clip: Optional[float],
        all_fluxes: bool,
        loopless_reactions: Set[str],
    ) -> None:
        self.model = model
        self.cycle_free_flux = cycle_free_flux
        self.loopless_reactions = loopless_reactions
        self.clip = abs_flux_clip
        self.all_fluxes = all_fluxes
        self.clip_constraint = None
        self.stop_at_clip = False
        model.objective_direction = sense
        if abs_flux_clip is None or cycle_free_flux:
            return

        # Apply pending removals of integer variables before checking the type.
        model.solver.update()
        if model.solver.is_integer:
            self._add_clip_target(sense, abs_flux_clip)
        elif not all_fluxes:
            # Early termination need not yield an optimal distribution.
            self.stop_at_clip = _set_cplex_objective_limit(model, sense, abs_flux_clip)

    def _add_clip_target(self, sense: str, clip: float) -> None:
        """Maximize min(flux, clip) or minimize max(flux, -clip) in a MILP."""
        model = self.model
        maximize = sense == "max"
        target = model.problem.Variable(
            "_fva_abs_flux_clip_target",
            lb=None if maximize else -clip,
            ub=clip if maximize else None,
        )
        self.clip_constraint = model.problem.Constraint(
            target,
            lb=None if maximize else 0,
            ub=0 if maximize else None,
            name="_fva_abs_flux_clip_constraint",
        )
        model.add_cons_vars([target, self.clip_constraint])
        model.objective = model.problem.Objective(target, direction=sense)

    def _set_flux_coefficient(self, reaction: "Reaction", coefficient: int) -> None:
        """Set the flux in the objective or in the constraint on target - flux."""
        if self.clip_constraint is None:
            expression = self.model.objective
        else:
            expression = self.clip_constraint
            coefficient = -coefficient
        expression.set_linear_coefficients(
            {
                reaction.forward_variable: coefficient,
                reaction.reverse_variable: -coefficient,
            }
        )

    def optimize(self, reaction_id: str) -> Tuple[str, float, Optional[pd.Series]]:
        """Compute a bound and optionally return the distribution attaining it."""
        model = self.model
        reaction = model.reactions.get_by_id(reaction_id)
        self._set_flux_coefficient(reaction, 1)
        try:
            model.slim_optimize()
            if self.stop_at_clip and model.solver.status != sutil.OPTIMAL:
                solution = model.solver.problem.solution
                if solution.get_status() == solution.status.abort_obj_limit:
                    bound = (
                        self.clip if model.objective_direction == "max" else -self.clip
                    )
                    return reaction_id, bound, None
            sutil.assert_optimal(
                model, f"Could not optimize flux through {reaction_id}"
            )

            fluxes = None
            if self.cycle_free_flux:
                if self.all_fluxes:
                    fluxes = loopless_fva_iter(model, reaction, solution=True).fluxes
                    value = fluxes[reaction_id]
                else:
                    value = loopless_fva_iter(model, reaction)
            elif reaction_id in self.loopless_reactions:
                value, fluxes = get_loopless_bound(model, reaction_id, self.all_fluxes)
            else:
                value = model.objective.value
                if self.all_fluxes:
                    fluxes = get_solution(model).fluxes
            if self.clip is not None:
                value = min(max(value, -self.clip), self.clip)
            return reaction_id, value, fluxes
        finally:
            self._set_flux_coefficient(reaction, 0)


def _init_worker(*args) -> None:
    """Build the worker once in each child process."""
    global _worker
    _worker = _FVAWorker(*args)


def _fva_step(reaction_id: str) -> Tuple[str, float, Optional[pd.Series]]:
    """Send only the reaction identifier to the worker process."""
    return _worker.optimize(reaction_id)


def _parse_reaction_requests(
    model: "Model",
    reaction_list: Optional[
        List[Union["Reaction", str, Tuple[Union["Reaction", str], str]]]
    ],
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Return the requested reaction IDs and the reactions requested per bound."""
    if reaction_list is None:
        reaction_ids = [r.id for r in model.reactions]
        return reaction_ids, {"minimum": reaction_ids, "maximum": reaction_ids}

    aliases = {"min": "minimum", "max": "maximum"}
    reaction_ids = []
    requested = {"minimum": set(), "maximum": set()}
    for entry in reaction_list:
        directions = ("minimum", "maximum")
        if isinstance(entry, tuple):
            if len(entry) != 2 or not isinstance(entry[1], str):
                raise ValueError("Expected a (reaction, direction) pair.")
            entry, direction = entry
            direction = direction.lower()
            direction = aliases.get(direction, direction)
            if direction not in requested:
                raise ValueError(
                    "Directional reaction requests must use 'min', 'max', "
                    "'minimum' or 'maximum'."
                )
            directions = (direction,)
        reaction_id = model.reactions.get_by_any([entry])[0].id
        if not any(reaction_id in ids for ids in requested.values()):
            reaction_ids.append(reaction_id)
        for direction in directions:
            requested[direction].add(reaction_id)
    return reaction_ids, {
        direction: [rxn_id for rxn_id in reaction_ids if rxn_id in ids]
        for direction, ids in requested.items()
    }


def _split_cyclic_requests(
    requested: Dict[str, List[str]],
    cyclic_reactions: List[str],
    cyclic_directions: List[Tuple[bool, bool]],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Split the requested bounds into those of non-cyclic and cyclic directions."""
    cyclic = {
        "minimum": {
            rxn_id
            for rxn_id, (negative, _) in zip(cyclic_reactions, cyclic_directions)
            if negative
        },
        "maximum": {
            rxn_id
            for rxn_id, (_, positive) in zip(cyclic_reactions, cyclic_directions)
            if positive
        },
    }
    non_cyclic_requests = {
        direction: [rxn_id for rxn_id in ids if rxn_id not in cyclic[direction]]
        for direction, ids in requested.items()
    }
    cyclic_requests = {
        direction: [rxn_id for rxn_id in ids if rxn_id in cyclic[direction]]
        for direction, ids in requested.items()
    }
    return non_cyclic_requests, cyclic_requests


def _total_flux(model: "Model") -> Basic:
    """Return the sum of the forward and reverse variables of all reactions."""
    return add(
        [
            variable
            for reaction in model.reactions
            for variable in (reaction.forward_variable, reaction.reverse_variable)
        ]
    )


def _add_objective_bounds(
    model: "Model",
    reference_model: "Model",
    fraction_of_optimum: Optional[float],
    pfba_factor: Optional[float],
) -> None:
    """Use the same objective and total flux bounds for all FVA subproblems.

    Compute both optima on the reference model, which includes loopless
    constraints when requested. Minimize total flux after imposing the
    objective bound, or with no objective bound if the fraction is None.
    """
    models = [model] if model is reference_model else [model, reference_model]
    if fraction_of_optimum is not None:
        optimum = reference_model.slim_optimize(
            error_value=None,
            message="There is no optimal solution for the chosen objective!",
        )
        bound = fraction_of_optimum * optimum
        for current in models:
            maximize = current.objective_direction == "max"
            constraint = current.problem.Constraint(
                current.objective.expression,
                lb=bound if maximize else None,
                ub=None if maximize else bound,
                name="fva_old_objective_constraint",
            )
            current.add_cons_vars([constraint])

    if pfba_factor is not None:
        if pfba_factor < 1.0:
            warn("The 'pfba_factor' should be larger or equal to 1.", UserWarning)
        with reference_model:
            reference_model.objective = reference_model.problem.Objective(
                _total_flux(reference_model), direction="min"
            )
            minimum_sum = reference_model.slim_optimize(error_value=None)
        for current in models:
            constraint = current.problem.Constraint(
                _total_flux(current),
                ub=pfba_factor * minimum_sum,
                name="flux_sum_constraint",
            )
            current.add_cons_vars([constraint])


def _optimize_reactions(
    model: "Model",
    reaction_ids: List[str],
    sense: str,
    cycle_free_flux: bool,
    abs_flux_clip: Optional[float],
    processes: int,
    all_fluxes: bool,
    loopless_reactions: Optional[Set[str]] = None,
) -> List[Tuple[str, float, Optional[pd.Series]]]:
    """Minimize or maximize the flux of each reaction, in parallel if requested."""
    if not reaction_ids:
        return []
    initargs = (
        model,
        sense,
        cycle_free_flux,
        abs_flux_clip,
        all_fluxes,
        loopless_reactions or set(),
    )
    processes = min(processes, len(reaction_ids))
    if processes > 1:
        # Each pool uses one objective direction for the entire batch.
        chunk_size = len(reaction_ids) // processes
        with ProcessPool(
            processes, initializer=_init_worker, initargs=initargs
        ) as pool:
            return list(
                pool.imap_unordered(_fva_step, reaction_ids, chunksize=chunk_size)
            )
    with model:
        worker = _FVAWorker(*initargs)
        return list(map(worker.optimize, reaction_ids))


def _confirm_clipped_bounds(
    model: "Model",
    candidates: List[Tuple[str, str]],
    abs_flux_clip: float,
    processes: int,
    all_fluxes: bool,
) -> Iterator[Tuple[str, str, Optional[pd.Series]]]:
    """Optimize the candidates and yield those whose bound reaches the clip."""
    for direction in ("minimum", "maximum"):
        sign = 1 if direction == "maximum" else -1
        rxn_ids = [rxn_id for rxn_id, d in candidates if d == direction]
        for rxn_id, bound, fluxes in _optimize_reactions(
            model,
            rxn_ids,
            sense=direction[:3],
            cycle_free_flux=False,
            abs_flux_clip=abs_flux_clip,
            processes=processes,
            all_fluxes=all_fluxes,
        ):
            if sign * bound >= abs_flux_clip:
                yield direction, rxn_id, fluxes


def _find_clipped_loopless_bounds(
    model: "Model",
    requested: Dict[str, List[str]],
    method: str,
    abs_flux_clip: float,
    cyclic_reactions: List[str],
    processes: int,
    all_fluxes: bool,
) -> Dict[str, Dict[str, Optional[pd.Series]]]:
    """Find requested bounds that reach `abs_flux_clip` without a loop.

    Each reaction found is mapped to a loopless flux distribution in which it
    reaches the clip if `all_fluxes` is set and to None otherwise. Bounds can
    be missed, so the remaining ones still have to be optimized.
    """
    targets = [
        (reaction_id, direction)
        for direction in ("minimum", "maximum")
        for reaction_id in requested[direction]
    ]
    logger.info(
        f"Screening {len(targets)} flux bounds for loopless fluxes "
        f"of at least {abs_flux_clip}."
    )

    result = {"minimum": {}, "maximum": {}}
    with model:
        # The screening only proposes candidates. They are confirmed by linear
        # programs on a copy without loopless constraints, in which the
        # directions without flux in the screening solution are closed.
        validation_model = model.copy()
        try:
            screening = ClippedFluxScreening(
                model, method, cyclic_reactions, targets, abs_flux_clip
            )
            while candidates := screening.next_candidates():
                with validation_model:
                    screening.close_inactive_directions(validation_model)
                    for direction, rxn_id, fluxes in _confirm_clipped_bounds(
                        validation_model,
                        candidates,
                        abs_flux_clip,
                        processes,
                        all_fluxes,
                    ):
                        result[direction][rxn_id] = fluxes
        except OptimizationError:
            logger.warning(
                "Screening for clipped loopless flux bounds failed. "
                "The remaining bounds are optimized one by one.",
                exc_info=True,
            )

    logger.info(
        f"Found {len(result['minimum']) + len(result['maximum'])} flux bounds "
        f"that reach {abs_flux_clip}."
    )

    return result


def flux_variability_analysis(
    model: "Model",
    reaction_list: Optional[
        List[Union["Reaction", str, Tuple[Union["Reaction", str], str]]]
    ] = None,
    loopless: Union[Optional[str], bool] = None,
    fraction_of_optimum: Optional[float] = 1.0,
    pfba_factor: Optional[float] = None,
    processes: Optional[int] = None,
    all_fluxes: bool = False,
    abs_flux_clip: Optional[float] = None,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]]:
    """Determine the minimum and maximum flux value for each reaction.

    Parameters
    ----------
    model : cobra.Model
        The model for which to run the analysis. It will *not* be modified.
    reaction_list : list of cobra.Reaction, str or tuple, optional
        The reactions for which to obtain min/max fluxes. A tuple of a
        reaction and "minimum" or "maximum" ("min" or "max" for short)
        requests only that bound. If None will use all reactions in the
        model (default None).
    loopless : str, "potentials", "fastSNP" or "cycleFreeFlux", optional
        Method for excluding cycles (default None). "cycleFreeFlux" is
        a heuristic. See the notes for details. Boolean values are deprecated.
    fraction_of_optimum : float, optional
        Multiply the optimum by this fraction to obtain a lower bound for
        maximization or an upper bound for minimization (default 1.0).
        Use None to leave the original objective unconstrained. A fraction
        of zero still imposes a bound of zero.
    pfba_factor : float, optional
        Add an additional constraint to the model that requires the total sum
        of absolute fluxes must not be larger than this value times the
        smallest possible sum of absolute fluxes, i.e., by setting the value
        to 1.1 the total sum of absolute fluxes must not be more than
        10% larger than the pFBA solution. Since the pFBA solution is the
        one that optimally minimizes the total flux sum, the `pfba_factor`
        should, if set, be larger than one. Setting this value may lead to
        more realistic predictions of the effective flux bounds
        (default None).
    processes : int, optional
        The number of parallel processes to run. If not explicitly passed,
        will be set from the global configuration singleton (default None).
    all_fluxes : bool, optional
        Return a flux distribution for each requested bound (default False).
        With "fastSNP" or "potentials", every distribution must satisfy the
        loopless constraints, which can increase run time. The distributions
        themselves are never clipped. With `abs_flux_clip`, the flux of the
        optimized reaction may exceed the reported magnitude.
    abs_flux_clip : float, optional
        Clip the reported bounds to the interval from ``-abs_flux_clip`` to
        ``abs_flux_clip`` without changing the model bounds. A finite value
        greater than `model.tolerance` allows the search to stop once a
        reaction reaches that magnitude (default None).

    Returns
    -------
    pandas.DataFrame or tuple of (pandas.DataFrame, dict of {str: pandas.DataFrame})
        A data frame with reaction identifiers as the index and two columns:
        - maximum: indicating the highest possible flux
        - minimum: indicating the lowest possible flux
        Directional reaction requests leave unrequested bounds as ``NaN``.
        If `all_fluxes` is True, a tuple whose second element is a dict
        with keys "maximum" and "minimum", each containing a DataFrame with
        the optimized reactions as rows/index and the obtained flux
        distributions for all reactions as columns. Unrequested directions
        have no corresponding row in these DataFrames.

    Raises
    ------
    cobra.exceptions.OptimizationError
        If an optimization fails, for example because the loopless
        constraints make the model infeasible.

    Notes
    -----
    This implements the fast version as described in [1]_. Please note that
    the flux distribution containing all minimal/maximal fluxes does not have
    to be a feasible solution for the model. Fluxes are minimized/maximized
    individually and a single minimal flux might require all others to be
    sub-optimal.

    Loopless analysis can substantially increase computation time.

    If `loopless` is set to "potentials" or "fastSNP", the optimal loopless
    flux bounds will be found by adding loopless constraints to the model.
    The "fastSNP" method uses the efficient Fast-SNP algorithm (see [2]_),
    while "potentials" uses metabolite potential variables. See
    :func:`add_loopless` for details of these loopless constraint
    formulations.

    With these two methods, the optimum for `fraction_of_optimum` and the
    minimal total flux for `pfba_factor` are loopless as well.

    If `loopless` is set to "cycleFreeFlux", the loops removal algorithm will be
    used (see [3]_). Note: this algorithm does not guarantee to find optimal bounds.

    References
    ----------
    .. [1] Computationally efficient flux variability analysis.
       Gudmundsson S, Thiele I.
       BMC Bioinformatics. 2010 Sep 29;11:489.
       doi: 10.1186/1471-2105-11-489, PMID: 20920235

    .. [2] Fast-SNP: a fast matrix pre-processing algorithm for efficient
       loopless flux optimization of metabolic models. Saa PA, Nielsen LK.
       Bioinformatics. 2016 Dec;32(24):3807–3814. doi: 10.1093/bioinformatics/btw555.

    .. [3] CycleFreeFlux: efficient removal of thermodynamically infeasible
       loops from flux distributions.
       Desouki AA, Jarre F, Gelius-Dietrich G, Lercher MJ.
       Bioinformatics. 2015 Jul 1;31(13):2159-65.
       doi: 10.1093/bioinformatics/btv096.
    """
    if loopless is not None and isinstance(loopless, bool):
        warn(
            "Passing a boolean value to the `loopless` argument is deprecated. "
            "Please pass either None, 'potentials', 'fastSNP' or 'cycleFreeFlux'.",
            DeprecationWarning,
            stacklevel=2,
        )
        loopless = "cycleFreeFlux" if loopless else None

    if loopless not in (None, "potentials", "fastSNP", "cycleFreeFlux"):
        raise ValueError(
            "The `loopless` argument must be either None, 'potentials', "
            "'fastSNP' or 'cycleFreeFlux'."
        )

    if abs_flux_clip is not None and (
        not np.isfinite(abs_flux_clip) or abs_flux_clip <= model.tolerance
    ):
        raise ValueError(
            "`abs_flux_clip` must be finite and greater than `model.tolerance`."
        )

    reaction_ids, requested = _parse_reaction_requests(model, reaction_list)

    if processes is None:
        processes = configuration.processes

    fva_result = pd.DataFrame(
        np.nan, index=reaction_ids, columns=["minimum", "maximum"]
    )
    flux_rows: Dict[str, Dict[str, pd.Series]] = {"minimum": {}, "maximum": {}}

    cyclic_reactions, cyclic_directions = [], []
    if loopless is not None:
        cyclic_reactions, cyclic_directions = find_cyclic_reactions(model)
    plain_requests, cyclic_requests = _split_cyclic_requests(
        requested, cyclic_reactions, cyclic_directions
    )
    loopless_requests = cyclic_requests

    use_loopless_constraints = loopless in ("fastSNP", "potentials")
    with model:
        loopless_model = model
        if use_loopless_constraints and cyclic_reactions:
            loopless_model = copy_with_loopless_constraints(
                model, loopless, cyclic_reactions
            )

        _add_objective_bounds(model, loopless_model, fraction_of_optimum, pfba_factor)
        if use_loopless_constraints and (
            all_fluxes
            or fva_requires_loopless_for_all_directions(
                model, cyclic_reactions, cyclic_directions
            )
        ):
            plain_requests = {"minimum": [], "maximum": []}
            loopless_requests = requested

        model.objective = Zero
        if loopless_model is not model:
            loopless_model.objective = Zero

        if (
            use_loopless_constraints
            and abs_flux_clip is not None
            and any(cyclic_requests.values())
        ):
            # Bounds that reach the clip are cheaper to find by screening
            # than by one MILP each. Screening adds its own, directional
            # loopless constraints to the base model, which has the same
            # objective bounds as the loopless model.
            clipped = _find_clipped_loopless_bounds(
                model=model,
                requested=cyclic_requests,
                method=loopless,
                abs_flux_clip=abs_flux_clip,
                cyclic_reactions=cyclic_reactions,
                processes=processes,
                all_fluxes=all_fluxes,
            )
            for direction, clipped_fluxes in clipped.items():
                sign = -1 if direction == "minimum" else 1
                for rxn_id, fluxes in clipped_fluxes.items():
                    fva_result.at[rxn_id, direction] = sign * abs_flux_clip
                    if fluxes is not None:
                        flux_rows[direction][rxn_id] = fluxes
            loopless_requests = {
                direction: [
                    rxn_id for rxn_id in ids if rxn_id not in clipped[direction]
                ]
                for direction, ids in loopless_requests.items()
            }

        for is_loopless, requests in (
            (False, plain_requests),
            (True, loopless_requests),
        ):
            if not any(requests.values()):
                continue

            number_of_bounds = sum(len(ids) for ids in requests.values())
            clip_info = (
                f" (with [{-abs_flux_clip}, {abs_flux_clip}] clip)"
                if abs_flux_clip is not None
                else ""
            )
            logger.info(
                f"Performing {'loopless ' if is_loopless else ''}"
                "flux variability analysis for "
                f"{number_of_bounds} flux bounds{clip_info}."
            )

            cycle_free_flux = loopless == "cycleFreeFlux" and (
                is_loopless or all_fluxes
            )
            loopless_reactions = (
                set(cyclic_reactions)
                if is_loopless and use_loopless_constraints
                else None
            )
            for direction in ("minimum", "maximum"):
                for rxn_id, value, fluxes in _optimize_reactions(
                    loopless_model if is_loopless else model,
                    requests[direction],
                    sense=direction[:3],
                    cycle_free_flux=cycle_free_flux,
                    loopless_reactions=loopless_reactions,
                    abs_flux_clip=abs_flux_clip,
                    processes=processes,
                    all_fluxes=all_fluxes,
                ):
                    fva_result.at[rxn_id, direction] = value
                    if fluxes is not None:
                        flux_rows[direction][rxn_id] = fluxes

    if all_fluxes:
        return (
            fva_result,
            {
                direction: pd.DataFrame.from_dict(
                    rows, orient="index", columns=[r.id for r in model.reactions]
                ).reindex([rxn_id for rxn_id in reaction_ids if rxn_id in rows])
                for direction, rows in flux_rows.items()
            },
        )
    return fva_result


def find_essential_genes(
    model: "Model",
    threshold: Optional[float] = None,
    processes: Optional[int] = None,
) -> Set["Gene"]:
    """Return a set of essential genes.

    A gene is considered essential if restricting the flux of all reactions
    that depend on it to zero causes the objective, e.g., the growth rate,
    to also be zero, below the threshold, or infeasible.

    Parameters
    ----------
    model : cobra.Model
        The model to find the essential genes for.
    threshold : float, optional
        Minimal objective flux to be considered viable. By default this is
        1% of the maximal objective (default None).
    processes : int, optional
        The number of parallel processes to run. Can speed up the computations
        if the number of knockouts to perform is large. If not explicitly
        passed, it will be set from the global configuration singleton
        (default None).

    Returns
    -------
    set of cobra.Gene
        Set of essential genes.

    """
    if threshold is None:
        threshold = model.slim_optimize(error_value=None) * 1e-02
    deletions = single_gene_deletion(model, method="fba", processes=processes)
    essential = deletions.loc[
        deletions["growth"].isna() | (deletions["growth"] < threshold), :
    ].ids
    return {model.genes.get_by_id(g) for ids in essential for g in ids}


def find_essential_reactions(
    model: "Model",
    threshold: Optional[float] = None,
    processes: Optional[int] = None,
) -> Set["Reaction"]:
    """Return a set of essential reactions.

    A reaction is considered essential if restricting its flux to zero
    causes the objective, e.g., the growth rate, to also be zero, below the
    threshold, or infeasible.


    Parameters
    ----------
    model : cobra.Model
        The model to find the essential reactions for.
    threshold : float, optional
        Minimal objective flux to be considered viable. By default this is
        1% of the maximal objective (default None).
    processes : int, optional
        The number of parallel processes to run. Can speed up the computations
        if the number of knockouts to perform is large. If not explicitly
        passed, it will be set from the global configuration singleton
        (default None).

    Returns
    -------
    set of cobra.Reaction
        Set of essential reactions.

    """
    if threshold is None:
        threshold = model.slim_optimize(error_value=None) * 1e-02
    deletions = single_reaction_deletion(model, method="fba", processes=processes)
    essential = deletions.loc[
        deletions["growth"].isna() | (deletions["growth"] < threshold), :
    ].ids
    return {model.reactions.get_by_id(r) for ids in essential for r in ids}
