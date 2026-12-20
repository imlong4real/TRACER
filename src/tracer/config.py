"""Pipeline configuration — typed dataclasses + TOML loader.

Phase A of the config migration: this module defines the dataclasses
that codify every tunable knob in the segmentation pipeline, plus a
loader that builds a `PipelineConfig` from layered TOML files.

Design notes
------------
* Code defaults are canonical. `configs/defaults.toml` is a
  human-readable export of those defaults. `tests/test_config.py`
  verifies the two agree, so the TOML stays in lock-step.
* Layered composition: ``defaults`` ← ``platforms/<name>.toml`` ← user
  override file. Each layer patches keys; sections are merged, not
  replaced wholesale.
* `[final_rescue]` accepts an ``inherit = "rescue"`` directive:
  resolved values from `[rescue]` are copied first, then the local
  keys override. One-level inherit only — no transitive chains.
* Frozen dataclasses → configs are hashable, can pin a run.
* `dump_receipt(cfg, path)` writes resolved values as JSON for the
  per-run receipt that ships alongside outputs (reproducibility).

Phase B will switch the runner to consume `PipelineConfig`; this
module is currently standalone — importing it has no effect on the
pipeline.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

# Python 3.11+ has tomllib in the stdlib; 3.10 (still in our CI matrix
# per pyproject.toml `requires-python = ">=3.9"`) needs the `tomli`
# backport. Same API; module name aliased.
if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]

# ---------------------------------------------------------------------------
# Per-stage configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase1Config:
    """Phase 1 (a/b/c) — nuclear-anchored greedy prune + admission.

    Phase 1b admission gate
    -----------------------
    The 1b gate decides whether a cytoplasmic / non-seed nuclear tx
    admits to the main cell via gene-fit to the seed. ``veto_mode``
    selects the gate:

    - ``"mean"``: admit when mean PMI(gene,seed)
      >= ``pmi_threshold``. Permissive — at lineage interfaces a few
      housekeeping/IFN positives can dilute strong opposing-lineage
      signal (see the EPCAM-vs-macrophage case study in the hybrid
      admission spec).
    - ``"hybrid"`` (default): real-signal filter + unanimous-min
      fast-pass + percentile-aggregator gate (``aggregator_percentile``,
      25 by default). Mirrors the Rescue hybrid kernel (see
      `_cy_prune._admission_test`); rejects cross-lineage candidates that
      the mean gate admits.
    - ``"min"``: veto on any seed pair with PMI < ``neg_npmi_threshold``.
      Strictest, rarely used outside diagnostic runs.
    """
    # 2026-05-13: pmi_threshold raised 0.05 → 0.2 to match the new
    # bootstrap-PMI calibration (PMI=0.2 = 1.22× chance in natural-log).
    pmi_threshold: float = 0.2
    tx_weighted_prune: bool = True
    # ------------------------------------------------------------------
    # Prune scope — ONE knob for the whole Prune stage (seed + admission).
    # ------------------------------------------------------------------
    # Seed source (1a) and admission (1b/1c) used to be two independent
    # booleans spanning four states, only two of which are coherent:
    #
    #   "nuclear" = nuclear seed + nuclear admit  (legacy)
    #   "cell"    = whole-cell seed + whole-cell admit  (default)
    #
    # The other two are incoherent; in particular nuclear-seed + cell-admit
    # was the shipped SPLIT-BRAIN state where a thin/incoherent nuclear seed
    # gated a whole-cell admission. ``prune_scope`` makes those unreachable
    # through the supported API.
    #
    # Default "cell": measured strictly better or neutral on every dataset
    # tried (VHD HC01 +495 cells / -710 partials; PDAC +39 cells, coherence
    # 0.818->0.833, negative-coherence cells 0.12%->0; ovarian 5k +6 cells).
    # The gain scales inversely with nuclear sampling depth. Choose
    # "nuclear" when the segmentation is doublet-heavy or low-confidence
    # (over-merged polygons), where anchoring identity on a single nucleus
    # is the safer prior.
    prune_scope: Literal["nuclear", "cell"] = "cell"

    # NOTE: the former per-half booleans ``nuclear_only_admit`` /
    # ``nuclear_seed_only`` were REMOVED (2026-08-23). Keeping them as
    # deprecated overrides re-opened the very hole ``prune_scope`` closes:
    # setting just one of them reproduces the split-brain state. The TOML
    # loader rejects unknown keys, and _RETIRED_KEYS gives these three a
    # migration hint naming the replacement (value-aware: nuclear_only_admit
    # true/false map to different prune_scope values).

    # 1b admission gate (mirrors RescueConfig's veto knobs)
    veto_mode: Literal["min", "mean", "hybrid"] = "hybrid"
    mean_admit_threshold: float = 0.2
    min_admit_threshold: float = 0.0
    aggregator_percentile: float = 25.0
    real_signal_threshold: float = 0.2
    neg_npmi_threshold: float = -0.2

    # When False, Phase-1b/1c veto a candidate whose real-signal PMI array vs
    # the (sub)seed is EMPTY (independent/orthogonal of the seed) instead of
    # defer-admitting it. For a collapsed 1-gene seed (doublet nucleus) the lone
    # seed gene is orthogonal to most genes, so the default (True) defer-admits
    # both anti-correlated programs into the main → negative doublet blob. Set
    # False to admit only seed-correlated genes → main = one clean program, the
    # second program falls to the rest-pile and 1c carves it as a partial
    # (splits the doublet). Trades Prune-stage coverage (recovered by Rescue)
    # for far fewer Mid-QC demotions. Wired via the _cy_prune module toggle set
    # around the Prune stage in the pipeline. 2026-08-17: default flipped
    # True->False. The −8% over-demotion on standard panels (PDAC ROI) only
    # appears under nuclear_only_admit=True; paired with the new
    # nuclear_only_admit=False default that penalty vanishes (see defaults.toml),
    # while dense / high-plex panels (Xenium 5k) gain the doublet split.
    admit_independent: bool = False

    # ------------------------------------------------------------------
    # Phase-1-time Mahalanobis-gated remerge (opt-in).
    # ------------------------------------------------------------------
    # Sibling of StitchConfig.mahalanobis_d_rescue applied one stage
    # earlier — between Phase1-QC and Rescue. For each entity pair
    # sharing a bin neighborhood (xy 8-Moore + ±1 z), if
    #
    #     maha_remerge_delta_c_floor < ΔC < 0   AND   D ≤ maha_remerge_d
    #
    # the two roots are unioned via DSU. The ΔC floor (≤ 0) protects
    # against fusing engulfment doublets where composition rejects
    # strongly. Default ``None`` = off (chosen on the RCC windows,
    # 2026-12-18: the remerge joined cross-type pieces); set e.g. 1.0 to
    # switch it on. Without a z axis (Visium HD)
    # the test becomes D − ΔC ≤ maha_remerge_2d_score_max, or the stage is
    # off when that is None: see StitchConfig.mahalanobis_d_rescue.
    maha_remerge_d: float | None = None
    maha_remerge_delta_c_floor: float = -0.2
    maha_remerge_2d_score_max: float | None = 0.66
    # "d_minus_dc": ΔC < 0 and D − ΔC ≤ maha_remerge_d (floor unused);
    # "d": the test above.
    maha_remerge_score: Literal["d", "d_minus_dc"] = "d_minus_dc"

    def resolve_scope(self) -> tuple[bool, bool]:
        """Return ``(seed_nuclear, admit_nuclear)`` for the Prune stage.

        Both halves come from ``prune_scope`` alone, which is what makes
        the incoherent mixed states unrepresentable.
        """
        nuclear = self.prune_scope == "nuclear"
        return nuclear, nuclear

    def __post_init__(self) -> None:
        if self.prune_scope not in ("nuclear", "cell"):
            raise ValueError(
                f"phase1.prune_scope must be 'nuclear' or 'cell'; "
                f"got {self.prune_scope!r}"
            )
        if not (-1.0 <= self.pmi_threshold <= 1.0):
            raise ValueError(
                f"phase1.pmi_threshold out of range: {self.pmi_threshold}"
            )
        if self.veto_mode not in ("min", "mean", "hybrid"):
            raise ValueError(
                f"phase1.veto_mode must be 'min'/'mean'/'hybrid'; "
                f"got {self.veto_mode!r}"
            )
        if not (0.0 <= self.aggregator_percentile <= 100.0):
            raise ValueError(
                f"phase1.aggregator_percentile must be in [0, 100]; "
                f"got {self.aggregator_percentile}"
            )
        if self.real_signal_threshold < 0.0:
            raise ValueError(
                f"phase1.real_signal_threshold must be >= 0; "
                f"got {self.real_signal_threshold}"
            )
        if self.maha_remerge_d is not None and not (
            self.maha_remerge_d > 0.0
        ):
            raise ValueError(
                f"phase1.maha_remerge_d must be > 0 when set; "
                f"got {self.maha_remerge_d}"
            )
        if not math.isfinite(self.maha_remerge_delta_c_floor):
            raise ValueError(
                f"phase1.maha_remerge_delta_c_floor must be finite; "
                f"got {self.maha_remerge_delta_c_floor}"
            )
        if self.maha_remerge_score not in ("d", "d_minus_dc"):
            raise ValueError(
                f"phase1.maha_remerge_score must be 'd' or 'd_minus_dc'; "
                f"got {self.maha_remerge_score!r}"
            )
        if self.maha_remerge_2d_score_max is not None and not (
            self.maha_remerge_2d_score_max > 0.0
        ):
            raise ValueError(
                f"phase1.maha_remerge_2d_score_max must be > 0 when set; "
                f"got {self.maha_remerge_2d_score_max}"
            )
        if self.maha_remerge_delta_c_floor > 0.0:
            raise ValueError(
                f"phase1.maha_remerge_delta_c_floor must be <= 0; "
                f"got {self.maha_remerge_delta_c_floor}"
            )


@dataclass(frozen=True)
class SplitPhase1Config:
    """Post-Phase-1 z-gap splitter (no-op when z column absent)."""
    dz_threshold_um: float = 2.0
    min_tx: int = 1
    min_entity_size: int = 2

    def __post_init__(self) -> None:
        if self.dz_threshold_um <= 0:
            raise ValueError(
                f"split_phase1.dz_threshold_um must be > 0; got {self.dz_threshold_um}"
            )
        if self.min_entity_size < 2:
            raise ValueError(
                f"split_phase1.min_entity_size must be >= 2; got {self.min_entity_size}"
            )


@dataclass(frozen=True)
class Phase1QcConfig:
    """Demote Phase-1 entities below this size threshold."""
    min_tx: int = 3

    def __post_init__(self) -> None:
        if self.min_tx < 1:
            raise ValueError(f"phase1_qc.min_tx must be >= 1; got {self.min_tx}")


@dataclass(frozen=True)
class Phase1RerankConfig:
    """Re-rank depth-1 entities under each parent cell by nuclear-tx
    count; promote the largest to the main `{cell_id}` slot.

    Defuses Phase 1's greedy 1a→1b→1c privilege when a partial ends up
    with more nuclear tx than the main. See
    `docs/superpowers/specs/2026-05-11-phase1-rerank-design.md`.

    2026-05-13: promoted to default-on after PDAC + lung cross-tissue
    validation (89%/67% retention, cell C mean 0.93 with strict-PMI
    defaults; no failure mode observed).
    """
    enabled: bool = True
    margin_tx: int = 1   # minimum (n_largest - n_runner_up) required
                         # to swap. margin_tx=1 ⇒ strict >.

    def __post_init__(self) -> None:
        if self.margin_tx < 1:
            raise ValueError(
                f"phase1_rerank.margin_tx must be >= 1; got {self.margin_tx}"
            )


@dataclass(frozen=True)
class Phase1ReassignConfig:
    """Phase-1 post-1c nuclear reassignment (Gap-B fix).

    Nuclear tx weakly admitted to the main seed, but strong-fit to a
    1c partial sub-seed, get moved to the partial. Wired in commit
    `8454454`; numpy-vectorized in `0217585` (3.1× speedup); Cython
    kernel `_cy_reassign` with OpenMP prange added 2026-05-13.

    Default-on since 2026-05-11 (commit `a9718fd`); promoted to FROZEN
    2026-05-13.
    """
    enabled: bool = True
    margin: float = 0.05   # min Δ(partial-fit - main-fit) PMI to trigger move

    def __post_init__(self) -> None:
        if self.margin < 0.0:
            raise ValueError(
                f"phase1_reassign.margin must be >= 0; got {self.margin}"
            )


@dataclass(frozen=True)
class DemoteConfig:
    """Demote entities smaller than `min_size` to unassigned (post-Stitch).

    Runs once between Stitch and Final Rescue. Catches sub-threshold
    entities that survived Stitch via lucky merges but are too small
    to be biologically meaningful.

    Promoted to FROZEN 2026-05-13.
    """
    min_size: int = 5

    def __post_init__(self) -> None:
        if self.min_size < 1:
            raise ValueError(
                f"demote.min_size must be >= 1; got {self.min_size}"
            )


@dataclass(frozen=True)
class RescueConfig:
    """Spatial-prior rescue veto (used by main Rescue and Final Rescue)."""
    veto_mode: Literal["min", "mean", "hybrid"] = "hybrid"
    min_admit_threshold: float = 0.0      # hybrid: unanimous-pos cutoff
    # 2026-05-13: mean_admit_threshold raised 0.1 → 0.5 to match the new
    # bootstrap-PMI calibration. Validated cell C mean 0.80→0.93 on PDAC.
    mean_admit_threshold: float = 0.5     # hybrid/mean: aggregate-pos cutoff
    neg_threshold: float = -0.2           # cluster-guard / min-mode veto; paired with phase1.pmi_threshold
    max_passes: int = 3
    bin_size_um: float = 2.0
    z_bound_um: float | None = None       # None → G * sqrt(2)
    cluster_guard_n: int = 3
    small_entity_guard_n: int = 0
    # 2026-05-13: aggregator_percentile lowered 50 → 25 (stricter; mean
    # is computed over the bottom-quartile of real-signal pairs).
    aggregator_percentile: float = 25.0
    # Real-players gate (cross-cutting, but Rescue-overridable). Pairs
    # with |PMI| ≤ this contribute neither to mean nor to count gates.
    # Unified to τ (= pmi_threshold 0.2) 2026-08-16 with the rst=τ default flip.
    real_signal_threshold: float = 0.2

    # ------------------------------------------------------------------
    # Rank policy — how a non-vetoed candidate is chosen among the
    # entities in the 9-bin × z-bound neighborhood of an orphan tx.
    # ------------------------------------------------------------------
    # "distance" : nearest-tx distance wins (legacy production behavior).
    # "witness"  : count of supporting tx (capped) wins; tie broken by
    #              `witness_tiebreak`. Inspired by Stitch's witness gate
    #              — see docs/superpowers/specs/2026-05-14-rescue-witness-
    #              rank-design.md (forthcoming).
    # 2026-05-15: promoted "distance" → "witness" after Cython port
    # (`_cy_prune.rescue_per_tx_batch` gained witness branch) and 2×2
    # PDAC ROI bench. Witness improves small-cell ARI in NOSEG
    # (0.496 → 0.581 on <20-tx cells) with ~11% wall overhead vs
    # distance Cython. SEG ARI cost is 0.047 — accepted in exchange
    # for coherence and small-cell wins.
    rank_policy: Literal["distance", "witness"] = "witness"

    # The following knobs are meaningful only when ``rank_policy ==
    # "witness"``; they are ignored under "distance". Defaults reflect
    # the 50 µm-ROI bench-derived starting point (MIN_ADMIT=3, CAP=3,
    # gene-fit tiebreak, small-component damper).
    witness_min_admit: int = 3
    # Effectively uncapped (a cap equal to witness_min_admit made every
    # eligible candidate tie). 5 chosen on the RCC windows (2026-12-18):
    # an uncapped count lets one large neighbour outvote better-fitting
    # small ones. NOSEG preset: 3.
    witness_cap: int = 5
    # Small-component witness damper. An entity contributes at most
    # ``ceil(entity_size / witness_small_component_cap_divisor)``
    # witnesses, capped further by ``witness_cap``. Damps the influence
    # of small entities without making them ineligible.
    witness_small_component_cap_divisor: int = 2
    # Tie-breaker when multiple candidates have the same (capped)
    # witness count: "distance" (nearest-tx) or "gene_fit" (highest
    # mean PMI of the orphan gene against the candidate's seed gene set).
    witness_tiebreak: Literal["distance", "gene_fit"] = "gene_fit"

    # Default ON, and it CHANGES OUTPUT relative to the legacy behavior --
    # this is deliberately not bit-exact. Set False to restore the legacy
    # partition exactly.
    #
    # Assigns unassigned tx whose gene is ABSENT from the PMI panel (e.g.
    # housekeeping ACTB, which self-eliminates from a PMI panel) to the first
    # assigned entity in their Moore neighborhood -- proximity only, no PMI.
    # Without it these zero-signal tx (57% of the residual nuclear-unassigned
    # pool on the PDAC panel; ACTB alone ~32%) can never be rescued and are
    # discarded at Finalize. Consumed by every rescue loop. Control/blank
    # probes are guarded out (``spatial.NONGENE_FEATURE_PREFIXES``), so it is
    # safe on unfiltered input. Rationale for defaulting ON: recovering
    # nucleus-interior housekeeping reads is a straightforward, panel-agnostic
    # win, and leaving them unrescued discards real signal.
    offpanel_first_entity: bool = True

    # When False, a candidate whose real-signal PMI array against the target
    # entity is EMPTY (no |PMI| > real_signal_threshold edge to ANY of the
    # entity's genes) is VETOED instead of defer-admitted. Default True =
    # legacy (defer-admit such orthogonal genes). Distinct from
    # ``offpanel_first_entity`` (off-panel, no gene index at all) and from the
    # percentile branch (which already vetoes strongly ANTI-correlated genes):
    # this gates ORTHOGONAL / unrelated ON-panel genes only. On a 5k-plex panel
    # at real_signal_threshold=0.2 the defer fires often, so setting the early
    # rescues strict (rescue.admit_independent=False) while keeping the final
    # mop-up permissive (final_rescue.admit_independent=True) trims ~70
    # genes/cell of coherence-neutral filler (coverage 97->94%) with cell
    # coherence unchanged. Wired via the _cy_prune module toggle set per rescue
    # stage in the pipeline.
    admit_independent: bool = True

    # ------------------------------------------------------------------
    # Convergence-aware early exit. After each Rescue pass, compare the
    # number admitted to the pre-pass unassigned-pool size. If the
    # ratio falls below this threshold, break the loop. Diminishing-
    # returns guard — saves wall on the asymptotic tail of large pools
    # (NOSEG) while letting fast-converging runs (SEG) exit naturally.
    #   0.0 = disabled (legacy: break only on zero admits)
    #   0.01 = 1 % gate (recommended for Final Rescue per 2x2 bench)
    # Applied independently to each rescue invocation (main Rescue,
    # Post-Group Rescue, Final Rescue).
    # ------------------------------------------------------------------
    early_exit_admit_ratio: float = 0.0

    # Post-Group Rescue pass count (the second Rescue stage in both
    # pipelines, after Group/cascade). Pulled out of the module-global
    # ``RESCUE_POST_GROUP_PASSES`` 2026-05-15. SEG default 3; NOSEG
    # platform preset raises to 5 — NOSEG enters Post-Group Rescue
    # with a much larger orphan pool, so the asymptotic admit-tail
    # extends further.
    post_group_passes: int = 3

    def __post_init__(self) -> None:
        if self.veto_mode not in ("min", "mean", "hybrid"):
            raise ValueError(
                f"rescue.veto_mode must be 'min'/'mean'/'hybrid'; got {self.veto_mode!r}"
            )
        if self.max_passes < 1:
            raise ValueError(
                f"rescue.max_passes must be >= 1; got {self.max_passes}"
            )
        if self.bin_size_um <= 0:
            raise ValueError(
                f"rescue.bin_size_um must be > 0; got {self.bin_size_um}"
            )
        if not (0.0 <= self.aggregator_percentile <= 100.0):
            raise ValueError(
                f"rescue.aggregator_percentile must be in [0, 100]; "
                f"got {self.aggregator_percentile}"
            )
        if self.real_signal_threshold < 0.0:
            raise ValueError(
                f"rescue.real_signal_threshold must be >= 0; "
                f"got {self.real_signal_threshold}"
            )
        if self.rank_policy not in ("distance", "witness"):
            raise ValueError(
                f"rescue.rank_policy must be 'distance' or 'witness'; "
                f"got {self.rank_policy!r}"
            )
        if self.witness_min_admit < 1:
            raise ValueError(
                f"rescue.witness_min_admit must be >= 1; "
                f"got {self.witness_min_admit}"
            )
        if self.witness_cap < 1:
            raise ValueError(
                f"rescue.witness_cap must be >= 1; got {self.witness_cap}"
            )
        if self.witness_small_component_cap_divisor < 1:
            raise ValueError(
                f"rescue.witness_small_component_cap_divisor must be >= 1; "
                f"got {self.witness_small_component_cap_divisor}"
            )
        if self.witness_tiebreak not in ("distance", "gene_fit"):
            raise ValueError(
                f"rescue.witness_tiebreak must be 'distance' or 'gene_fit'; "
                f"got {self.witness_tiebreak!r}"
            )
        if not (0.0 <= self.early_exit_admit_ratio <= 1.0):
            raise ValueError(
                f"rescue.early_exit_admit_ratio must be in [0.0, 1.0]; "
                f"got {self.early_exit_admit_ratio}"
            )
        if self.post_group_passes < 0:
            raise ValueError(
                f"rescue.post_group_passes must be >= 0; "
                f"got {self.post_group_passes}"
            )


@dataclass(frozen=True)
class GroupConfig:
    """Phase 2 — entity grouping: the density cascade.

    Density-anchor + shared seed core: each window's densest 3x3 bins of
    unassigned tx give one partial, the rest go back to the pool. Emits
    ``cascade_<n>-1`` partial labels. Auto-floor selects the
    density-threshold floor at runtime by walking down candidate
    thresholds until ``target_cov`` of residual tx is captured (with a
    ``hard_min`` lower bound).

    The cascade's internal params (bin size, territory radius, per-pair
    PMI threshold, min anchor tx) are shared between the SEG and NOSEG
    paths; the auto-floor params (target_cov, hard_min) are per-pipeline
    because SEG-residual is sparser than the full NOSEG pool.

    The legacy spatial-CC backend (``annotate_unassigned_components_fast``,
    ``UNASSIGNED_<n>`` components) and its switches were retired in
    unified-prune step 7; see ``_RETIRED_KEYS``.
    """
    # Cascade auto-floor — per pipeline (different residual density regimes)
    seg_cascade_target_cov: float = 0.65
    seg_cascade_hard_min: int = 2
    noseg_cascade_target_cov: float = 0.65
    noseg_cascade_hard_min: int = 2

    # Cascade internal params — shared between SEG and NOSEG paths
    cascade_bin_size_um: float = 2.0           # G in cascade_as_residual_handler
    cascade_territory_radius_bins: int = 1      # Moore radius (3×3 = 9 bins)
    cascade_pmi_threshold: float = 0.2          # mirrors phase1.pmi_threshold
    cascade_min_anchor_tx: int = 3

    # Post-steps on the cascade's partials, right after Group (each one
    # separately switchable; 0 or None = off, 0 being the TOML spelling).
    # Only `cascade_` labels are touched.
    # z-split: same rule as Split-Phase1 (a window spans all z, so stacked
    # fragments can fuse); size QC: like Phase1-QC, at Demote's minimum.
    cascade_split_dz_um: float | None = 2.0
    cascade_qc_min_tx: int | None = 5

    def __post_init__(self) -> None:
        # Cascade params
        if not (0.0 < self.seg_cascade_target_cov <= 1.0):
            raise ValueError(
                f"group.seg_cascade_target_cov must be in (0, 1]; got {self.seg_cascade_target_cov}"
            )
        if not (0.0 < self.noseg_cascade_target_cov <= 1.0):
            raise ValueError(
                f"group.noseg_cascade_target_cov must be in (0, 1]; got {self.noseg_cascade_target_cov}"
            )
        if self.seg_cascade_hard_min < 2:
            raise ValueError(
                f"group.seg_cascade_hard_min must be >= 2; got {self.seg_cascade_hard_min}"
            )
        if self.noseg_cascade_hard_min < 2:
            raise ValueError(
                f"group.noseg_cascade_hard_min must be >= 2; got {self.noseg_cascade_hard_min}"
            )
        if self.cascade_bin_size_um <= 0:
            raise ValueError(
                f"group.cascade_bin_size_um must be > 0; got {self.cascade_bin_size_um}"
            )
        if self.cascade_territory_radius_bins < 1:
            raise ValueError(
                f"group.cascade_territory_radius_bins must be >= 1; got {self.cascade_territory_radius_bins}"
            )
        if not (-1.0 <= self.cascade_pmi_threshold <= 1.0):
            raise ValueError(
                f"group.cascade_pmi_threshold out of range: {self.cascade_pmi_threshold}"
            )
        if self.cascade_min_anchor_tx < 1:
            raise ValueError(
                f"group.cascade_min_anchor_tx must be >= 1; got {self.cascade_min_anchor_tx}"
            )
        if self.cascade_split_dz_um is not None and self.cascade_split_dz_um < 0:
            raise ValueError(
                f"group.cascade_split_dz_um must be >= 0 (0 = off); got {self.cascade_split_dz_um}"
            )
        if self.cascade_qc_min_tx is not None and self.cascade_qc_min_tx < 0:
            raise ValueError(
                f"group.cascade_qc_min_tx must be >= 0 (0 = off); got {self.cascade_qc_min_tx}"
            )


@dataclass(frozen=True)
class StitchConfig:
    """Phase 4 — hierarchical entity stitching.

    Mirrors the production call in
    ``tests/_pipeline_runner.py::run_segmented_pipeline`` (and the
    symmetric NOSEG path) at the time of typing (2026-05-14). All
    values are the production defaults active after the
    `bugfix/stitch-dist-threshold` merge:

      * ``deltaC_min=0.03`` (raised 0.0 → 0.03 on 2026-05-09 to prevent
        NOSEG supercell formation; SEG insensitive).
      * ``c_union_bypass=0.9`` + ``c_union_bypass_max_n_tx=50``: admit
        ΔC-failing pairs when C(union) ≥ 0.9 AND merged n_tx ≤ 50.
        Recovers within-cell fragment consolidations where both parents
        are at C ≈ 1.0 and ΔC has no headroom; size cap keeps the
        bypass targeted at within-cell, not cross-compartment.
      * ``max_merger_depth=3``: post-acceptance merger-tree depth cap.
        Blocks chain-style growth.
      * ``min_local_tx_per_entity=3``: per-entity witness floor in the
        shared bin neighborhood. Capped at min(threshold, entity n_tx)
        internally.
      * ``min_local_tx_partial_pair=2``: the same floor for pairs where
        neither side is a whole cell (SEG; NOSEG preset keeps 3).

    Decomposable-coherence + DSU + heap fast path (``use_decomposable_
    stitch=True`` in ``stitching.py``) is ⚪ PLANNED as opt-in — not
    represented here yet.
    """
    # Coherence metric
    mode: Literal["count", "primitives"] = "count"
    metric: Literal["pmi", "npmi"] = "pmi"
    penalize_simplicity: bool = True
    # 2026-11-19: SEG default loosened 0.03 -> -0.3 together with the
    # merge-time guards below (whole-cell guard, merged-C floor, realized
    # coherence-drop floor), as chosen on GBM. NOSEG keeps 0.03 (platform preset), the
    # value that stopped supercells there.
    deltaC_min: float = -0.3

    # C(union) bypass for ΔC-failing pairs
    c_union_bypass: float | None = 0.9
    c_union_bypass_max_n_tx: int | None = 50

    # Merger-tree depth cap (NOSEG preset keeps 3)
    max_merger_depth: int | None = 50

    # Merge-time guards, checked on every merge Stitch is about to make.
    # None (Python) or -inf (TOML) = off. NOSEG preset turns all three off.
    #   merged_c_min           C(union) >= this.
    #   cell_delta_c_min       a merge involving a whole cell needs ΔC >= this.
    #   cumulative_delta_c_min realized coherence drop: C(union) minus the
    #                          tx-weighted mean Stitch-entry C of all its
    #                          constituents >= this. Mahalanobis merges count,
    #                          so -0.6 leaves room for one legitimate rescue.
    merged_c_min: float | None = 0.0
    cell_delta_c_min: float | None = 0.0
    cumulative_delta_c_min: float | None = -0.6
    # Realized-drop floor for Mahalanobis merges only (first pass and
    # rescue). None = use cumulative_delta_c_min.
    mahalanobis_cumulative_delta_c_min: float | None = None
    # After each merge, re-score the new group against its neighbours
    # (grid candidates only). NOSEG preset: off.
    requeue_neighbours: bool = True

    # Spatial gate
    candidate_source: Literal["grid", "delaunay"] = "grid"
    bin_size_um: float = 2.0                    # xy bin (G)
    # z bin size (µm). Accepts:
    #   - a positive float (explicit; the historical Xenium default 1.0),
    #   - the string "auto" → resolved from the observed z-plane spacing at
    #     run time (see tracer.zscale.resolve_g_z_um); required for
    #     discrete-plane platforms (CosMx 0.8 µm, MERFISH 1.5 µm),
    #   - None → legacy within-cell auto_Gz estimator.
    # Platform presets set this (cosmx=0.8, merfish=1.5); Xenium/Atera keep 1.0.
    g_z_um: float | str | None = 1.0
    z_neighbor_depth: int = 1                   # ±depth z bins
    # xy reach between bins: "4", "8" (Moore-1) or "R<N>" (Moore-N).
    # Default "8" for SEG and NOSEG. Moore-2 ("R2") lets partials attach across
    # an empty bin and, with deltaC_min -0.3, chain into long thin entities.
    neighborhood: str = "8"
    dist_threshold_um: float = 5.0              # max 3D distance for candidate pairs

    # Witness floor (per-entity tx count in shared bin neighborhood)
    min_local_tx_per_entity: int = 3
    # 2026-12-14: pairs of two non-cells (partial / component) use this floor
    # instead; pairs with a whole cell keep min_local_tx_per_entity. Chosen on
    # GBM: partial pieces of one cell often touch along a thin seam, and a
    # wrong merge into a whole cell is the costly error. NOSEG preset keeps 3.
    min_local_tx_partial_pair: int = 2

    # Mahalanobis-D RESCUE on borderline-ΔC pairs.
    # When `mahalanobis_d_rescue` is set (recommended ~1.0), the loop
    # OVERRIDES a Stitch reject (ΔC gate or cell guard) for
    # candidate pairs whose:
    #     ΔC > rescue_delta_c_floor    AND    D ≤ mahalanobis_d_rescue
    # i.e. when composition borderline-rejects AND the two tx clouds
    # are geometrically enmeshed (low Mahalanobis D relative to the
    # pooled covariance structure). Recovers EMT-like cells where the
    # panel's epi/mes anti-correlation drags ΔC slightly negative on a
    # legitimate single-cell merge. Default 1.0 ships the rescue on
    # (PDAC 2 mm: ~1.8 k cell-consolidations that ΔC alone misses);
    # set to ``None`` to disable.
    #
    # The `rescue_delta_c_floor` (must be ≤ 0) bounds how strongly
    # composition may reject before geometry can override it. A rescued
    # merge skips cell_delta_c_min (merged_c_min and the realized-drop
    # floor cumulative_delta_c_min still apply). Note the
    # engulfment doublet jikammne (ΔC = -0.49, D ≈ 0.5) was kept split by
    # the old -0.2 floor and falls inside the -0.5 band.
    # An earlier veto-direction Maha implementation was superseded —
    # the witness floor `min_local_tx_per_entity` already gates the
    # accept path adequately; geometry's useful contribution is the
    # rescue, not a veto.
    #
    # Needs a measured z. The rescue treats "both tx clouds fill one
    # volume" as evidence for one cell. With z collapsed (Visium HD bins
    # all at z = 0), two cells stacked in the section thickness look the
    # same as one cell with two programs. The xy-only D is never larger
    # than the 3D D, so the same cut would accept more pairs; without z the
    # rescue uses `mahalanobis_2d_score_max` instead (gate stat
    # `mahalanobis_2d_rule`), or switches off when that is None (gate stat
    # `mahalanobis_off_no_z`).
    mahalanobis_d_rescue: float | None = 1.0
    # Rescue rule when the input has no z:
    #     ΔC > rescue_delta_c_floor    AND    D − ΔC ≤ mahalanobis_2d_score_max
    # 0.66 keeps the 3D cut's chance level with one axis fewer:
    # P(χ²₃ ≤ 1²) = P(χ²₂ ≤ 0.66²) ≈ 0.2. Tuned by dropping z from a 3D
    # section and comparing with the 3D decisions; no 2D measure (D, bin
    # overlap) reproduced them, so this trades rescues for some merges of
    # cells stacked in z. None = off.
    mahalanobis_2d_score_max: float | None = 0.66
    # 2026-11-24: SEG floor -0.2 -> -0.5. The rescue is tried whenever
    # Stitch rejects a pair: below deltaC_min, or above it but blocked by
    # cell_delta_c_min.
    # NOSEG preset keeps -0.2 (its deltaC_min is 0.03).
    rescue_delta_c_floor: float = -0.5
    # NOSEG preset keeps the previous behaviour for the five below.
    # Mahalanobis test: "d_minus_dc" = D − ΔC ≤ mahalanobis_d_rescue (floor
    # unused), "d" = D ≤ it with ΔC > rescue_delta_c_floor. No z: always
    # D − ΔC ≤ mahalanobis_2d_score_max.
    mahalanobis_score: Literal["d", "d_minus_dc"] = "d_minus_dc"
    # All Mahalanobis merges first, then Stitch with the rescue off.
    mahalanobis_first_pass: bool = True
    # ΔC against the "max" of the two sides' C or their "tx_weighted" mean
    # (also used by the Phase-1 remerge).
    delta_c_reference: Literal["max", "tx_weighted"] = "tx_weighted"
    # Stitch pops by "delta_c", or "witness_frac" = witness fraction + ΔC
    # (smaller side's tx in contact bins / its size, capped at 1).
    merge_order: Literal["delta_c", "witness_frac"] = "witness_frac"
    # Stitch refuses pairs with a lower witness fraction. None / 0 = off.
    witness_frac_min: float | None = 0.35

    def __post_init__(self) -> None:
        if not (-1.0 <= self.deltaC_min <= 1.0):
            raise ValueError(
                f"stitch.deltaC_min out of range: {self.deltaC_min}"
            )
        nb = str(self.neighborhood)
        if not (nb in ("0", "4", "8")
                or (nb.startswith("R") and nb[1:].isdigit() and int(nb[1:]) >= 1)):
            raise ValueError(
                f"stitch.neighborhood must be '0', '4', '8' or 'R<N>' (N >= 1); "
                f"got {self.neighborhood!r}"
            )
        _m = self.mahalanobis_cumulative_delta_c_min
        if _m is not None and not (-1.0 <= _m <= 1.0):
            raise ValueError(
                f"stitch.mahalanobis_cumulative_delta_c_min must be in [-1, 1] or None; got {_m}"
            )
        for _name in ("merged_c_min", "cell_delta_c_min", "cumulative_delta_c_min"):
            _v = getattr(self, _name)
            if _v is not None and _v == float("-inf"):
                # TOML has no null; -inf (no floor) is its spelling of off.
                object.__setattr__(self, _name, None)
            elif _v is not None and not (-1.0 <= _v <= 1.0):
                raise ValueError(
                    f"stitch.{_name} must be in [-1, 1], -inf (off) or None; got {_v}"
                )
        if self.c_union_bypass is not None and not (0.0 <= self.c_union_bypass <= 1.0):
            raise ValueError(
                f"stitch.c_union_bypass out of range: {self.c_union_bypass}"
            )
        if (self.c_union_bypass_max_n_tx is not None
                and self.c_union_bypass_max_n_tx < 1):
            raise ValueError(
                f"stitch.c_union_bypass_max_n_tx must be >= 1; "
                f"got {self.c_union_bypass_max_n_tx}"
            )
        if self.max_merger_depth is not None and self.max_merger_depth < 1:
            raise ValueError(
                f"stitch.max_merger_depth must be >= 1; got {self.max_merger_depth}"
            )
        if self.bin_size_um <= 0:
            raise ValueError(
                f"stitch.bin_size_um must be > 0; got {self.bin_size_um}"
            )
        if isinstance(self.g_z_um, str):
            if self.g_z_um.strip().lower() != "auto":
                raise ValueError(
                    f"stitch.g_z_um string must be 'auto'; got {self.g_z_um!r}"
                )
        elif self.g_z_um is not None and self.g_z_um <= 0:
            raise ValueError(
                f"stitch.g_z_um must be > 0, 'auto', or null; got {self.g_z_um}"
            )
        if self.z_neighbor_depth < 0:
            raise ValueError(
                f"stitch.z_neighbor_depth must be >= 0; got {self.z_neighbor_depth}"
            )
        if self.dist_threshold_um <= 0:
            raise ValueError(
                f"stitch.dist_threshold_um must be > 0; got {self.dist_threshold_um}"
            )
        if self.min_local_tx_per_entity < 0:
            raise ValueError(
                f"stitch.min_local_tx_per_entity must be >= 0; "
                f"got {self.min_local_tx_per_entity}"
            )
        if self.min_local_tx_partial_pair < 0:
            raise ValueError(
                f"stitch.min_local_tx_partial_pair must be >= 0; "
                f"got {self.min_local_tx_partial_pair}"
            )
        if self.mahalanobis_d_rescue is not None and not (
            self.mahalanobis_d_rescue > 0.0
        ):
            raise ValueError(
                f"stitch.mahalanobis_d_rescue must be > 0 when set; "
                f"got {self.mahalanobis_d_rescue}"
            )
        if self.mahalanobis_2d_score_max is not None and not (
            self.mahalanobis_2d_score_max > 0.0
        ):
            raise ValueError(
                f"stitch.mahalanobis_2d_score_max must be > 0 when set; "
                f"got {self.mahalanobis_2d_score_max}"
            )
        for _name, _val, _ok in (
            ("mahalanobis_score", self.mahalanobis_score, ("d", "d_minus_dc")),
            ("delta_c_reference", self.delta_c_reference, ("max", "tx_weighted")),
            ("merge_order", self.merge_order, ("delta_c", "witness_frac")),
        ):
            if _val not in _ok:
                raise ValueError(f"stitch.{_name} must be one of {_ok}; got {_val!r}")
        if self.witness_frac_min is not None and self.witness_frac_min == 0.0:
            # TOML has no null; 0 (no floor) is its spelling of off.
            object.__setattr__(self, "witness_frac_min", None)
        elif self.witness_frac_min is not None and not (0.0 < self.witness_frac_min <= 1.0):
            raise ValueError(
                f"stitch.witness_frac_min must be in (0, 1], 0 (off) or None; "
                f"got {self.witness_frac_min}"
            )
        if not math.isfinite(self.rescue_delta_c_floor):
            raise ValueError(
                f"stitch.rescue_delta_c_floor must be finite; "
                f"got {self.rescue_delta_c_floor}"
            )
        if self.rescue_delta_c_floor > 0.0:
            raise ValueError(
                f"stitch.rescue_delta_c_floor must be <= 0; "
                f"got {self.rescue_delta_c_floor}"
            )


# Mid-QC and Post-Group Rescue remain untyped for now. Mid-QC's
# coherence-floor knob is still being tuned per-platform; Post-Group
# Rescue shares `RescueConfig` (just runs the same call site with the
# same knobs). Both will be promoted as their scope settles.


@dataclass(frozen=True)
class BootstrapConfig:
    """`compute_pmi_bootstrap` config-recommended defaults.

    These are the flavor-C "production" settings (PMI metric, per-gene
    size-band filter, dual-tau, set_neg_one). The function's own Python
    signature defaults stay backward-compatible (legacy NPMI, no
    per-gene filter) for callers that don't go through the config — but
    callers using `load_config()` get the recommended settings. The
    `tests/test_config.py::test_defaults_toml_matches_dataclass_defaults`
    test enforces lockstep with `configs/defaults.toml`.

    Platform presets (e.g. `xenium.toml`) layer on top of these to add
    platform-specific knobs that depend on column availability (e.g.
    `nuclear_only=true` requires `overlaps_nucleus`).
    """
    # Pre-filter pipeline
    nuclear_only: bool = False                  # platform-only (needs overlaps_nucleus column)
    nucleus_col: str = "overlaps_nucleus"
    percentile_filter: tuple[float, float] | None = None       # global percentile is biased; off
    per_gene_percentile_filter: tuple[float, float] | None = (5.0, 95.0)  # ← flavor-C default
    memory_optimize: bool = True
    # Bootstrap engine
    metric: Literal["pmi", "npmi"] = "pmi"      # ← flavor-C default (was npmi)
    tau_low: float = 0.05
    tau_high: float = 0.20                      # ← flavor-C dual-tau default (was single 0.05)
    alpha: float = 0.1
    ci_level: float = 0.95
    max_bootstraps: int = 10_000
    coarse_block: int = 200
    refine_block: int = 500
    min_samples_for_ci: int = 30
    subsample_size: int | None = 25_000         # ← flavor-C default (was None / full pop)
    # Evidence gates
    min_occurrences_per_context: int = 2
    min_expected_cooccur_for_evidence: float = 10.0
    # When None → falls back to min_expected_cooccur_for_evidence (legacy
    # behavior: same threshold gates evidence and bootstrap eligibility).
    # Set explicitly to control how rare-cooccurrence pairs are routed:
    #   higher value → more pairs sent to legacy_only (no bootstrap CI)
    #   0.0          → bootstrap every high-evidence pair (wide CIs for sparse)
    min_expected_cooccur_for_bootstrap: float | None = 10.0  # ← flavor-C default (explicit; None → fall back to evidence threshold)
    # When True, k=0 pairs with E_full ≥ min_expected_cooccur_for_evidence
    # are classified as `neg_one` (mutual-exclusion sentinel; W = -1 for
    # NPMI metric, W = -log(E_full) for PMI). When False, those pairs
    # are classified as `indeterminate` and left absent from W. Matches
    # the legacy compute_npmi `set_neg_one` semantics, but the gate uses
    # E_full (not marginal probability).
    set_neg_one: bool = True

    def __post_init__(self) -> None:
        # Coerce TOML lists → tuples for frozen-dataclass hashability.
        for fname in ("percentile_filter", "per_gene_percentile_filter"):
            v = getattr(self, fname)
            if isinstance(v, list):
                object.__setattr__(self, fname, tuple(v))
        if self.metric not in ("pmi", "npmi"):
            raise ValueError(
                f"bootstrap.metric must be 'pmi' or 'npmi'; got {self.metric!r}"
            )
        if not (0.0 <= self.tau_low <= self.tau_high):
            raise ValueError(
                f"bootstrap requires 0 <= tau_low <= tau_high; got "
                f"({self.tau_low}, {self.tau_high})"
            )
        if not (0.0 <= self.alpha):
            raise ValueError(f"bootstrap.alpha must be >= 0; got {self.alpha}")
        if not (0.0 < self.ci_level < 1.0):
            raise ValueError(
                f"bootstrap.ci_level must be in (0, 1); got {self.ci_level}"
            )
        if self.percentile_filter is not None:
            lo, hi = self.percentile_filter
            if not (0.0 <= lo < hi <= 100.0):
                raise ValueError(
                    f"bootstrap.percentile_filter must satisfy 0 <= lo < hi <= 100; "
                    f"got {self.percentile_filter}"
                )
        if self.per_gene_percentile_filter is not None:
            lo, hi = self.per_gene_percentile_filter
            if not (0.0 <= lo < hi <= 100.0):
                raise ValueError(
                    f"bootstrap.per_gene_percentile_filter must satisfy "
                    f"0 <= lo < hi <= 100; got {self.per_gene_percentile_filter}"
                )

    @property
    def tau(self) -> float | tuple[float, float]:
        """Convenience: returns tau as the function expects it."""
        if self.tau_low == self.tau_high:
            return self.tau_low
        return (self.tau_low, self.tau_high)


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelConfig:
    """Recipe for a depth-corrected (cPMI) reference panel.

    Configures `tracer.conflict_reference.build_depth_corrected_reference`,
    the estimator behind `scripts/build_panels.py`. Distinct from `BootstrapConfig`,
    which configures the resampling `compute_pmi_bootstrap` path.

    WHY `promote` MATTERS MOST: the pipeline resolves a panel's edge weight as
    ``"PMI" if "PMI" in columns`` (pipeline.py:1640, 2037) and cannot be told
    which estimator that column holds. Whatever lands in `PMI` is what TRACER
    consumes.

    TWO RECIPES, and they INVERT on `promote` and `strategy`:

    WITH an scRNA reference -- these defaults (`xgt1_cpmi_balanced_rep`).
        Cell-type balanced with replacement; xgt1 presence; cPMI promoted;
        depth binned on n_genes, because the xgt1 rule
        ``count > (e-1)*lib/1e4`` already conditions on library size, which
        makes total_counts the wrong covariate.

    WITHOUT one (nuclear / in-situ) -- `load_config(panel_preset="nuclear")`
        (`nucgrid_pmi`). Label-free grid3 balancing and NAIVE PMI. This is
        INTERIM, not an endorsement: naive PMI on nuclei is depth-confounded
        (67% of pairs positive, median +0.46; the marginal-product null
        under-predicts E by ~59% when libraries vary 200x). cPMI is better
        PER CELL there (size-matched entropy 0.2845 vs 0.3576) but the
        nuclear reference is evidence-starved -- O median 13 vs 86 for scRNA
        -- so against PMI_THR=0.2 read as an effect size it admits too little
        (retention 54-78% vs 91%). Fix with more nuclei, not a lower
        threshold, then switch `promote` to cPMI.
        grid3 is nuclear-ONLY: on scRNA it loses to cell-type labels
        (0.2976 vs 0.2361).
    """

    #: Reference draw. rep/capped need a cell-type column; grid3/grid4 are
    #: label-free; vanilla is unbalanced.
    strategy: Literal["rep", "capped", "vanilla", "grid3", "grid4"] = "rep"
    #: Presence arms to build. xgt1 = log1p(CP10k) with min_count=1, i.e.
    #: count > (e-1)*lib/1e4. NOTE xgt1 is a NO-OP on nuclear input
    #: ((e-1)*lib/1e4 maxes at 0.036 there); it is active on scRNA (28.7% of
    #: lung cells, 39% of PDAC).
    arms: tuple[str, ...] = ("xgt1",)
    #: Which estimator is copied into the `PMI` column the pipeline reads.
    promote: Literal["cPMI", "PMI"] = "cPMI"
    #: Covariate the cPMI null is binned on. Inert for the naive-PMI column,
    #: which never reads E.
    depth_metric: Literal["total_counts", "n_genes"] = "n_genes"
    min_det_cells: int = 25
    n_depth_bins: int = 25
    seed: int = 0
    #: Conjunctive magnitude cut (drop only if BOTH |PMI| and |cPMI| <= tau).
    #: OFF by default and it should stay that way -- truncation is NOT
    #: behaviour-neutral. Absent edges are PERMISSIVE in the pipeline
    #: (skipped, not vetoed), so a thinner panel ADMITS MORE: a 12.2%
    #: conjunctive cut on lung moved cells 49,155 -> 49,809 and whole-cell
    #: RCTD entropy 0.227 -> 0.252.
    min_abs_value: float | None = None
    #: Per-gene rank cut: keep each gene's K strongest partners by |cPMI|
    #: (one ranking per gene; an edge survives if in the top-K of either
    #: endpoint). A memory lever for whole-transcriptome panels.
    top_k_per_gene: int | None = None

    def __post_init__(self) -> None:
        if self.promote not in ("cPMI", "PMI"):
            raise ValueError(
                f"panel.promote must be 'cPMI' or 'PMI'; got {self.promote!r}"
            )
        if self.strategy not in ("rep", "capped", "vanilla", "grid3", "grid4"):
            raise ValueError(f"panel.strategy invalid: {self.strategy!r}")
        if self.depth_metric not in ("total_counts", "n_genes"):
            raise ValueError(f"panel.depth_metric invalid: {self.depth_metric!r}")
        if self.min_det_cells < 1:
            raise ValueError("panel.min_det_cells must be >= 1")
        if self.n_depth_bins < 1:
            raise ValueError("panel.n_depth_bins must be >= 1")
        if self.top_k_per_gene is not None and self.top_k_per_gene < 1:
            raise ValueError("panel.top_k_per_gene must be >= 1 or None")
        import warnings
        if "xgt1" in tuple(self.arms) and self.depth_metric == "total_counts":
            warnings.warn(
                "panel.depth_metric='total_counts' with an xgt1 arm: the xgt1 "
                "presence rule already conditions on library size, so the "
                "depth-conditioned null double-counts it. Use n_genes.",
                UserWarning, stacklevel=2,
            )
        if self.min_abs_value is not None:
            warnings.warn(
                f"panel.min_abs_value={self.min_abs_value} truncates the panel. "
                "This is NOT behaviour-neutral: absent edges are permissive in "
                "the pipeline (skipped, not vetoed), so a thinner panel admits "
                "MORE. Measured on lung: a 12.2% cut moved whole-cell entropy "
                "0.227 -> 0.252.",
                UserWarning, stacklevel=2,
            )


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline config. `final_rescue` defaults to a copy of
    `rescue` with `small_entity_guard_n = 0`; override by passing an
    explicit `RescueConfig` or via the `[final_rescue] inherit = "rescue"`
    pattern in TOML."""
    phase1: Phase1Config = field(default_factory=Phase1Config)
    split_phase1: SplitPhase1Config = field(default_factory=SplitPhase1Config)
    phase1_qc: Phase1QcConfig = field(default_factory=Phase1QcConfig)
    phase1_rerank: Phase1RerankConfig = field(default_factory=Phase1RerankConfig)
    phase1_reassign: Phase1ReassignConfig = field(default_factory=Phase1ReassignConfig)
    rescue: RescueConfig = field(default_factory=RescueConfig)
    group: GroupConfig = field(default_factory=GroupConfig)
    stitch: StitchConfig = field(default_factory=StitchConfig)
    demote: DemoteConfig = field(default_factory=DemoteConfig)
    final_rescue: RescueConfig = field(
        default_factory=lambda: RescueConfig(
            small_entity_guard_n=0,
            # 2026-05-15: SEG-friendly default — 3 passes, no gate.
            # Validated against 2×2 PDAC ROI: SEG FR pass 3 admits ~0.3%
            # of pool (asymptote). NOSEG benefits from more passes; use
            # `load_config(platform="noseg")` to get max_passes=5.
            max_passes=3,
        )
    )
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    panel: PanelConfig = field(default_factory=PanelConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


_PKG_DIR = Path(__file__).resolve().parent
_DEFAULT_CONFIGS_DIR = _PKG_DIR / "configs"

_SECTION_TO_CLS: dict[str, type] = {
    "phase1": Phase1Config,
    "split_phase1": SplitPhase1Config,
    "phase1_qc": Phase1QcConfig,
    "phase1_rerank": Phase1RerankConfig,
    "phase1_reassign": Phase1ReassignConfig,
    "rescue": RescueConfig,
    "group": GroupConfig,
    "stitch": StitchConfig,
    "demote": DemoteConfig,
    "final_rescue": RescueConfig,
    "bootstrap": BootstrapConfig,
    "panel": PanelConfig,
}


def _load_toml(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge — override wins, sections merge, scalars replace."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_inherit(merged: dict[str, Any]) -> dict[str, Any]:
    """Resolve any `inherit = "<other_section>"` directives.

    One level only: the listed section's resolved values are copied
    in, then the local keys override. The `inherit` key itself is
    stripped from the output. Raises on cycles or bad targets.
    """
    out = dict(merged)
    for section, body in list(merged.items()):
        if not isinstance(body, dict):
            continue
        target = body.get("inherit")
        if target is None:
            continue
        if target == section:
            raise ValueError(f"[{section}] inherits from itself")
        if target not in merged or not isinstance(merged[target], dict):
            raise ValueError(
                f"[{section}] inherits from missing section [{target}]"
            )
        if "inherit" in merged[target]:
            raise ValueError(
                f"[{section}] inherits from [{target}] which itself inherits "
                f"— transitive inherit not supported"
            )
        resolved = dict(merged[target])
        for k, v in body.items():
            if k == "inherit":
                continue
            resolved[k] = v
        out[section] = resolved
    return out


def _to_dataclass(merged: dict[str, Any]) -> PipelineConfig:
    """Map a resolved dict to PipelineConfig, ignoring unknown sections."""
    kwargs: dict[str, Any] = {}
    for section, cls in _SECTION_TO_CLS.items():
        body = merged.get(section, {})
        if not isinstance(body, dict):
            raise ValueError(f"section [{section}] must be a table; got {type(body).__name__}")
        # Filter unknown keys with a clear error rather than silently dropping.
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(body) - valid_fields
        if unknown:
            hints = [h for h in (_retired_key_hint(section, k, body[k])
                                 for k in sorted(unknown)) if h]
            if hints:
                raise ValueError(
                    f"[{section}] uses key(s) removed in a breaking change: "
                    + "; ".join(hints)
                )
            raise ValueError(
                f"[{section}] contains unknown keys: {sorted(unknown)} "
                f"(valid: {sorted(valid_fields)})"
            )
        kwargs[section] = cls(**body)
    return PipelineConfig(**kwargs)


# Keys removed in a breaking change, with the migration to write instead.
# A stale config should not just fail -- it should say what replaced the key.
# Values are callables of the offending value so the hint can be specific
# (e.g. nuclear_only_admit=true maps to a different scope than false).
_RETIRED_KEYS: dict[tuple[str, str], Any] = {
    ("phase1", "nuclear_only_admit"): lambda v: (
        'replaced by phase1.prune_scope = '
        + ('"nuclear"' if v else '"cell"')
        + ' -- one enum now sets BOTH the Phase-1a seed source and 1b/1c '
          'admission, so the two halves cannot disagree'
    ),
    ("phase1", "nuclear_seed_only"): lambda v: (
        'replaced by phase1.prune_scope = '
        + ('"nuclear"' if v else '"cell"')
    ),
    ("phase1", "seed_coherence_floor"): lambda v: (
        'removed -- it was never wired (the pipeline used a module constant) '
        'and fired 0-1 times per ROI. Coherence is gated at Mid-QC instead; '
        'delete this key'
    ),
    ("group", "seg_residual_cascade"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
    ("group", "noseg_cascade"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
    ("group", "legacy_bin_size_um"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
    ("group", "legacy_neighborhood"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
    ("group", "legacy_k"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
    ("group", "legacy_dist_threshold"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
    ("group", "legacy_min_comp_size"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
    ("group", "legacy_npmi_threshold"): lambda v: (
        'removed -- the legacy spatial-CC Group backend was retired '
        '(unified-prune step 7); Group is always the density cascade. '
        'Delete this key'
    ),
}


def _retired_key_hint(section: str, key: str, value: Any) -> str | None:
    """Migration guidance for a removed key, or None if it is just unknown."""
    fn = _RETIRED_KEYS.get((section, key))
    if fn is None:
        return None
    try:
        return f"{key}: {fn(value)}"
    except Exception:  # never let a hint break the real error
        return None


def load_config(
    path: str | Path | None = None,
    *,
    platform: str | None = None,
    panel_preset: str | None = None,
) -> PipelineConfig:
    """Load a pipeline config.

    Layering: ``configs/defaults.toml`` ← (optional)
    ``configs/platforms/<platform>.toml`` ← (optional)
    ``configs/panels/<panel_preset>.toml`` ← (optional) ``path``.
    Each layer patches keys.

    Parameters
    ----------
    path
        Optional user-override TOML file. Top of the layer stack.
    platform
        Optional platform-preset name (file under ``configs/platforms/``,
        without the ``.toml`` suffix). E.g. ``"xenium_3d"`` or
        ``"vhd_unsegmented"``.
    panel_preset
        Optional PANEL-recipe preset (file under ``configs/panels/``). This
        axis is ORTHOGONAL to ``platform``: it selects the reference-panel
        recipe, not the assay. ``None`` keeps the with-scRNA-reference recipe
        in ``defaults.toml``; ``"nuclear"`` switches to the label-free,
        naive-PMI recipe for in-situ input with no matched reference. The two
        invert on ``panel.promote`` and ``panel.strategy``.

    Returns
    -------
    PipelineConfig
        Frozen, fully-resolved config.
    """
    defaults_path = _DEFAULT_CONFIGS_DIR / "defaults.toml"
    merged: dict[str, Any] = _load_toml(defaults_path) if defaults_path.exists() else {}

    if platform is not None:
        plat_path = _DEFAULT_CONFIGS_DIR / "platforms" / f"{platform}.toml"
        if not plat_path.exists():
            available = sorted(
                p.stem for p in (_DEFAULT_CONFIGS_DIR / "platforms").glob("*.toml")
            ) if (_DEFAULT_CONFIGS_DIR / "platforms").exists() else []
            raise FileNotFoundError(
                f"Unknown platform {platform!r}; available: {available}"
            )
        merged = _deep_merge(merged, _load_toml(plat_path))

    if panel_preset is not None:
        panel_path = _DEFAULT_CONFIGS_DIR / "panels" / f"{panel_preset}.toml"
        if not panel_path.exists():
            available = sorted(
                p.stem for p in (_DEFAULT_CONFIGS_DIR / "panels").glob("*.toml")
            ) if (_DEFAULT_CONFIGS_DIR / "panels").exists() else []
            raise FileNotFoundError(
                f"Unknown panel_preset {panel_preset!r}; available: {available}"
            )
        merged = _deep_merge(merged, _load_toml(panel_path))
    if path is not None:
        merged = _deep_merge(merged, _load_toml(Path(path)))

    merged = _resolve_inherit(merged)
    return _to_dataclass(merged)


# ---------------------------------------------------------------------------
# Run-receipt dumper (JSON — deps-free, machine-readable, easy to diff)
# ---------------------------------------------------------------------------


def _normalize_for_json(obj: Any) -> Any:
    """Recursively coerce tuples → lists so JSON roundtrip is symmetric.
    asdict() preserves tuples, but json.dumps converts them to lists;
    without this normalization, `loaded == asdict(cfg)` after a roundtrip
    fails on any tuple-typed field."""
    if isinstance(obj, dict):
        return {k: _normalize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(v) for v in obj]
    return obj


def to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    """Recursively convert a PipelineConfig to a plain nested dict.
    Tuples are normalized to lists so the dict round-trips through JSON
    cleanly (`json.dumps` converts tuples → lists, and the loaded form
    must compare equal to this dict)."""
    return _normalize_for_json(asdict(cfg))


def dump_receipt(cfg: PipelineConfig, path: str | Path) -> None:
    """Write resolved config to JSON. Companion to a pipeline run; lets
    anyone reading the output later replay the exact same parameters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(to_dict(cfg), f, indent=2, sort_keys=True)


__all__ = [
    "Phase1Config",
    "SplitPhase1Config",
    "Phase1QcConfig",
    "Phase1RerankConfig",
    "Phase1ReassignConfig",
    "RescueConfig",
    "GroupConfig",
    "DemoteConfig",
    "BootstrapConfig",
    "PipelineConfig",
    "load_config",
    "to_dict",
    "dump_receipt",
]
