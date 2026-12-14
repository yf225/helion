"""A tree search that tunes inside structural families before it compares them.

``LFBOTreeSearch`` starts its search paths from the fastest members of the
initial population. On a surface whose structures each need some of their own
settings changed before they show what they can do, those members are usually
one structure, and every other structure is judged by whatever settings its
first representative happened to have.

``FamilyTreeSearch`` reads two statements from the backend's search surface
(``BackendSearchSurface``):

``structural_keys``
    The config keys whose combination of values is a structural family.
``joint_refinement_groups``
    Groups of config keys that act together, so that changing one of a group
    alone says little: each group is crossed as a whole.

Without ``structural_keys`` the class is ``LFBOTreeSearch``. With them, after
the initial population has been benchmarked:

1. Refinement. For the fastest member of each of the ``refined_families``
   fastest families, and for each group of ``joint_refinement_groups``, the
   bounded joint neighbourhood of ``compiler_refinement_candidates`` is
   benchmarked: every combination of the group's values while the product is
   at most ``MAX_REFINEMENT_JOINT_PRODUCT``, one key at a time beyond that.
   All of it is one generation.
2. Paths. One search path for each of the ``copies`` fastest families, started
   from that family's fastest member and held to its structural values; and
   ``free_paths`` unconstrained paths from the fastest members overall, so the
   search can still leave every family.

Nothing here knows a backend: what a family is and which keys act together
are the surface's statements, the order and the budget are this class's.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .base_search import performance
from .compiler_refinement import MAX_REFINEMENT_PARENTS
from .compiler_refinement import compiler_refinement_candidates
from .config_fragment import _immutable_fragment_key
from .effort_profile import PATTERN_SEARCH_DEFAULTS
from .surrogate_pattern_search import LFBOTreeSearch

if TYPE_CHECKING:
    from collections.abc import Hashable
    from collections.abc import MutableSet
    from collections.abc import Sequence

    from .._compiler.cute.autotune.flash_search import FlashStructuralSearchConfig
    from ..runtime.config import Config
    from .base_search import PopulationMember
    from .base_search import _AutotunableKernel
    from .pattern_search import InitialPopulationStrategy


class FamilyTreeSearch(LFBOTreeSearch):
    """``LFBOTreeSearch`` with one search path per structural family (module docstring)."""

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        *,
        free_paths: int = 1,
        refined_families: int = MAX_REFINEMENT_PARENTS,
        num_neighbors: int = 200,
        frac_selected: float = 0.10,
        radius: int = 2,
        initial_population: int = PATTERN_SEARCH_DEFAULTS.initial_population,
        copies: int = PATTERN_SEARCH_DEFAULTS.copies,
        max_generations: int = PATTERN_SEARCH_DEFAULTS.max_generations,
        min_improvement_delta: float = 0.001,
        quantile: float = 0.1,
        patience: int = 1,
        similarity_penalty: float = 1.0,
        initial_population_strategy: InitialPopulationStrategy | None = None,
        best_available_pad_random: bool = PATTERN_SEARCH_DEFAULTS.best_available_pad_random,
        num_neighbors_cap: int = -1,
        finishing_rounds: int = 0,
        polish_rounds: int = 10,
        compile_timeout_lower_bound: float = PATTERN_SEARCH_DEFAULTS.compile_timeout_lower_bound,
        compile_timeout_quantile: float = PATTERN_SEARCH_DEFAULTS.compile_timeout_quantile,
        flash_structural_search: FlashStructuralSearchConfig | None = None,
    ) -> None:
        super().__init__(
            kernel=kernel,
            args=args,
            num_neighbors=num_neighbors,
            frac_selected=frac_selected,
            radius=radius,
            initial_population=initial_population,
            copies=copies,
            max_generations=max_generations,
            min_improvement_delta=min_improvement_delta,
            quantile=quantile,
            patience=patience,
            similarity_penalty=similarity_penalty,
            initial_population_strategy=initial_population_strategy,
            best_available_pad_random=best_available_pad_random,
            num_neighbors_cap=num_neighbors_cap,
            finishing_rounds=finishing_rounds,
            polish_rounds=polish_rounds,
            compile_timeout_lower_bound=compile_timeout_lower_bound,
            compile_timeout_quantile=compile_timeout_quantile,
            flash_structural_search=flash_structural_search,
        )
        self.free_paths = free_paths
        self.refined_families = refined_families
        surface = self.config_spec.search_surface
        known = self.config_gen._key_to_flat_indices
        self._structural_keys: tuple[str, ...] = tuple(
            key for key in surface.structural_keys if key in known
        )
        self._joint_groups: tuple[tuple[str, ...], ...] = tuple(
            group
            for group in (
                tuple(key for key in keys if key in known)
                for keys in surface.joint_refinement_groups
            )
            if group
        )
        # What the family phases did, for the caller's record.
        self.family_report: dict[str, object] = {
            "structural_keys": self._structural_keys,
            "joint_groups": self._joint_groups,
        }

    def _family_of(self, config: Config) -> Hashable:
        return _immutable_fragment_key(
            [config.config.get(key) for key in self._structural_keys]
        )

    def _family_leaders(self) -> dict[Hashable, PopulationMember]:
        """The fastest finite member of every family, fastest family first."""
        leaders: dict[Hashable, PopulationMember] = {}
        members = sorted(self._one_member_per_kernel(self.population), key=performance)
        for member in members:
            if math.isfinite(member.perf):
                leaders.setdefault(self._family_of(member.config), member)
        return leaders

    def _run_flash_structural_qualification(
        self,
        visited: MutableSet[Config],
        *,
        initial_population: Sequence[PopulationMember] | None = None,
    ) -> int:
        """The seam between the initial population and the search paths."""
        generations = super()._run_flash_structural_qualification(
            visited, initial_population=initial_population
        )
        if not self._structural_keys or self.config_spec.cute_flash_search_enabled:
            return generations
        return generations + self._refine_family_leaders(visited, 1 + generations)

    def _refine_family_leaders(
        self, visited: MutableSet[Config], generation: int
    ) -> int:
        """Benchmark the joint neighbourhoods of the family leaders; 1 when a
        generation was spent on it, else 0."""
        leaders = [*self._family_leaders().values()][: max(0, self.refined_families)]
        members: list[PopulationMember] = []
        per_group: list[int] = []
        for keys in self._joint_groups:
            before = len(members)
            for candidate in compiler_refinement_candidates(
                self.config_gen, [leader.config for leader in leaders], keys
            ):
                member = self.make_unbenchmarked(candidate.flat_values)
                if member is None or member.config in visited:
                    continue
                visited.add(member.config)
                members.append(member)
            per_group.append(len(members) - before)
        self.family_report.update(
            families_seen=len(self._family_leaders()),
            families_refined=len(leaders),
            refinement_candidates=per_group,
        )
        if not members:
            return 0
        self.log(
            f"Generation {generation} starting: family refinement, {len(members)} "
            f"candidates over {len(leaders)} families and {len(self._joint_groups)} key groups"
        )
        self.set_generation(generation)
        self.benchmark_population(members, desc=f"Generation {generation}:")
        self.population = self._without_source_aliases(
            [*self.population, *members], members
        )
        self.rebenchmark_population(
            self.population, desc=f"Generation {generation}: verifying top configs"
        )
        for member in members:
            self._append_training_sample(
                self.config_gen.encode_config(member.flat_values),
                member.perf,
                member.config,
                member.fn,
                member=member,
            )
        self._fit_surrogate()
        self.population.sort(key=performance)
        self.log(f"Generation {generation} complete:", self.statistics)
        return 1

    def _select_starting_paths(
        self,
    ) -> list[tuple[PopulationMember, tuple[tuple[str, object], ...]]]:
        if not self._structural_keys or self.config_spec.cute_flash_search_enabled:
            return super()._select_starting_paths()
        paths: list[tuple[PopulationMember, tuple[tuple[str, object], ...]]] = []
        for member in [*self._family_leaders().values()][: self.copies]:
            paths.append(
                (
                    member,
                    tuple(
                        (key, member.config.config.get(key))
                        for key in self._structural_keys
                    ),
                )
            )
        free = [
            member
            for member in self._one_member_per_kernel(self.population)
            if math.isfinite(member.perf)
        ]
        free.sort(key=performance)
        paths.extend((member, ()) for member in free[: max(0, self.free_paths)])
        self.family_report.update(family_paths=len(paths) - min(len(free), max(0, self.free_paths)),
                                  free_paths=min(len(free), max(0, self.free_paths)))
        return paths
