"""Stitch merge-time guards and neighbour re-queueing (2026-11-19).

Ported from the GBM Stitch prototype and made the SEG defaults together
with the looser ΔC_min (-0.3) and depth cap 5:

* ``merged_c_min``           merged coherence C(union) must be >= this;
* ``cell_delta_c_min``       a merge involving a whole cell needs ΔC >= this;
* ``cumulative_delta_c_min`` realized coherence drop, C(union) minus the
                             tx-weighted mean Stitch-entry C, >= this;
* ``requeue_neighbours``     after a merge, re-score the new group against
                             its neighbours (grid candidates).

The synthetic pipeline fixtures never reach these guards (their stage
labels are identical with and without them), so each guard is pinned here
on hand-built entity pairs with a known ΔC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tracer.pipeline as P
from tracer.config import StitchConfig, load_config
from tracer.stitching import (
    _LAST_GATE_STATS,
    apply_stitching_to_transcripts_memory_efficient,
)
from tests.test_stitch_mahalanobis_rescue import _build_aux_and_pools, _gauss_entity

# overlap 0.70 / cross -0.3 gives ΔC ≈ -0.18: accepted at deltaC_min -0.3,
# rejected by the -0.1 whole-cell guard.
KW = dict(candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
          dist_threshold=10.0, deltaC_min=-0.3, max_merger_depth=None,
          c_union_bypass=None, mahalanobis_d_rescue=None, show_progress=False)


def _pair(etype_a="partial", seed=0):
    rng = np.random.default_rng(seed)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    a = _gauss_entity("a-1-1", 60, (0.0, 0.0, 0.0), 2.0, pool_a, rng)
    b = _gauss_entity("b-1-1", 60, (1.0, 0.0, 0.0), 2.0, pool_b, rng)
    if etype_a == "cell":
        a["tracer_id"], a["_etype"] = "a", "cell"
    return aux, pd.concat([a, b], ignore_index=True)


def _n(df, aux, **kw):
    out, _ = apply_stitching_to_transcripts_memory_efficient(df.copy(), aux=aux, **{**KW, **kw})
    return out["tracer_id"].astype(str).nunique()


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------
def test_pair_merges_without_guards():
    aux, df = _pair()
    assert _n(df, aux) == 1


def test_merged_c_min_blocks_low_union_coherence():
    aux, df = _pair()
    assert _n(df, aux, merged_c_min=0.0) == 1          # C(union) is positive here
    assert _n(df, aux, merged_c_min=0.999) == 2        # but not this high
    assert _LAST_GATE_STATS["blocked_merged_c"] >= 1


def test_cell_guard_applies_only_to_whole_cells():
    aux, df = _pair(etype_a="partial")
    assert _n(df, aux, cell_delta_c_min=-0.1) == 1     # two partials: guard silent
    aux, df = _pair(etype_a="cell")
    assert _n(df, aux) == 1                            # cell + partial, no guard
    assert _n(df, aux, cell_delta_c_min=-0.1) == 2     # ΔC ≈ -0.18 < -0.1
    assert _LAST_GATE_STATS["blocked_cell_guard"] >= 1
    assert _n(df, aux, cell_delta_c_min=-0.25) == 1    # looser guard lets it through


def test_realized_floor_blocks_a_large_drop():
    """One merge dropping C by ≈ 0.18 fits a -0.3 floor but not a -0.1 one."""
    aux, df = _pair()
    assert _n(df, aux, cumulative_delta_c_min=-0.3) == 1
    assert _n(df, aux, cumulative_delta_c_min=-0.1) == 2
    assert _LAST_GATE_STATS["blocked_cumulative_dc"] >= 1


def _three_programs(core=7, uniq=3, cross=-0.3, within=0.6):
    """Three programs sharing `core` genes, each with `uniq` own genes that
    conflict (cross) with the other programs' own genes."""
    genes = [f"G{i:03d}" for i in range(core + 3 * uniq)]
    shared = list(range(core))
    W = np.full((len(genes),) * 2, cross, dtype=np.float32)
    pools = []
    for k in range(3):
        idx = shared + list(range(core + k * uniq, core + (k + 1) * uniq))
        pools.append([genes[i] for i in idx])
        for i in idx:
            W[i, idx] = within
    np.fill_diagonal(W, np.nan)
    return {"W": W, "gene_to_idx": {g: i for i, g in enumerate(genes)}}, pools


def test_realized_floor_stops_a_chain():
    """Three fragments in a row with three different programs. With a loose
    per-merge gate both merges happen. A -0.3 floor allows the first merge
    and blocks the second: the drop is measured from the fragments' entry
    C, so it accumulates along the chain instead of resetting each merge."""
    aux, pools = _three_programs()
    rng = np.random.default_rng(3)
    df = pd.concat([_gauss_entity(f"{k}-1-1", 60, (3.0 * i, 0.0, 0.0), 1.0, pools[i], rng)
                    for i, k in enumerate("abc")], ignore_index=True)
    assert _n(df, aux, deltaC_min=-0.9) == 1
    assert _LAST_GATE_STATS["merges_total"] == 2
    assert _n(df, aux, deltaC_min=-0.9, cumulative_delta_c_min=-0.3) == 2
    assert _LAST_GATE_STATS["merges_total"] == 1
    assert _LAST_GATE_STATS["blocked_cumulative_dc"] >= 1


def test_rescued_merge_skips_cell_guard_not_realized_floor():
    """A ΔC-rejected cell + partial pair (drop ≈ 0.18) that the Mahalanobis
    rescue admits is merged despite the -0.1 whole-cell guard, but the
    realized-drop floor counts rescued merges: -0.3 lets it through, -0.1
    keeps it split."""
    aux, df = _pair(etype_a="cell")
    strict = dict(deltaC_min=0.03, cell_delta_c_min=-0.1)
    maha = dict(mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.5)
    assert _n(df, aux, **strict) == 2                  # gate rejects, no rescue
    assert _n(df, aux, **strict, **maha, cumulative_delta_c_min=-0.3) == 1
    assert _LAST_GATE_STATS["mahalanobis_rescues"] >= 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 1
    assert _LAST_GATE_STATS["blocked_cell_guard"] == 0
    assert _LAST_GATE_STATS["blocked_cumulative_dc"] == 0
    assert _n(df, aux, **strict, **maha, cumulative_delta_c_min=-0.1) == 2
    assert _LAST_GATE_STATS["mahalanobis_rescues"] >= 1
    assert _LAST_GATE_STATS["blocked_cumulative_dc"] >= 1


def test_rescue_is_tried_when_the_cell_guard_rejects():
    """Stitch and the rescue are separate branches. This cell + partial pair
    (ΔC ≈ -0.18) passes the -0.3 gate, so it never failed the gate; the -0.1
    whole-cell guard rejects it in the Stitch branch, and the rescue still
    gets to admit it."""
    aux, df = _pair(etype_a="cell")
    assert _n(df, aux, cell_delta_c_min=-0.1) == 2                 # Stitch alone: guard blocks
    assert _LAST_GATE_STATS["blocked_cell_guard"] >= 1
    assert _n(df, aux, cell_delta_c_min=-0.1, mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.5) == 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 1
    assert _LAST_GATE_STATS["blocked_cell_guard"] == 0


def test_rescue_joins_an_already_merged_group():
    """A cell's own fragments merge through the gate first; a piece that
    sits on the merged group (ΔC ≈ -0.18, below the gate) is still rescued.
    a1 + a2 share a program; b is the enmeshed piece only the rescue admits."""
    rng = np.random.default_rng(7)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    a1 = _gauss_entity("a-1-1", 60, (0.0, 0.0, 0.0), 2.0, pool_a, rng)
    a2 = _gauss_entity("a-2-1", 60, (1.0, 0.0, 0.0), 2.0, pool_a, rng)
    b = _gauss_entity("b-1-1", 60, (0.5, 0.0, 0.0), 2.0, pool_b, rng)
    df = pd.concat([a1, a2, b], ignore_index=True)
    assert _n(df, aux, deltaC_min=0.03) == 2                    # no rescue: a1+a2, b apart
    assert _n(df, aux, deltaC_min=0.03, mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.5) == 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 1


def test_rescued_merge_still_needs_merged_c():
    aux, df = _pair(etype_a="cell")
    assert _n(df, aux, deltaC_min=0.03, merged_c_min=0.999,
              mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.5) == 2
    assert _LAST_GATE_STATS["blocked_merged_c"] >= 1


@pytest.mark.parametrize("off", [None, float("-inf")])
def test_guards_off_spellings_change_nothing(off):
    aux, df = _pair(etype_a="cell")
    base = _n(df, aux)
    assert _n(df, aux, merged_c_min=off, cell_delta_c_min=off,
              cumulative_delta_c_min=off) == base


# --------------------------------------------------------------------------
# Re-queueing
# --------------------------------------------------------------------------
def test_requeue_rescores_neighbours_after_a_merge():
    rng = np.random.default_rng(3)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    parts = [_gauss_entity(f"{k}-1-1", 60, (3.0 * i, 0.0, 0.0), 2.0,
                           pool_a if i % 2 == 0 else pool_b, rng)
             for i, k in enumerate("abc")]
    df = pd.concat(parts, ignore_index=True)
    _n(df, aux, requeue_neighbours=False)
    assert _LAST_GATE_STATS["requeued_pairs"] == 0
    _n(df, aux, requeue_neighbours=True)
    assert _LAST_GATE_STATS["requeued_pairs"] >= 1


def test_requeue_keeps_rescue_band_pairs():
    """After a1 + a2 merge, the group is re-scored against b. Their ΔC
    (≈ -0.18) fails the 0.03 gate but sits in the rescue band, so the pair
    goes back on the heap for the rescue."""
    rng = np.random.default_rng(7)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    df = pd.concat([_gauss_entity("a-1-1", 60, (0.0, 0.0, 0.0), 2.0, pool_a, rng),
                    _gauss_entity("a-2-1", 60, (1.0, 0.0, 0.0), 2.0, pool_a, rng),
                    _gauss_entity("b-1-1", 60, (0.5, 0.0, 0.0), 2.0, pool_b, rng)],
                   ignore_index=True)
    rescue = dict(deltaC_min=0.03, requeue_neighbours=True,
                  mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.5)
    assert _n(df, aux, **rescue) == 1
    assert _LAST_GATE_STATS["requeued_band_pairs"] >= 1
    _n(df, aux, **{**rescue, "mahalanobis_d_rescue": None})
    assert _LAST_GATE_STATS["requeued_band_pairs"] == 0      # no rescue, no band


def test_requeue_is_grid_only():
    rng = np.random.default_rng(5)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    df = pd.concat([_gauss_entity(f"e{i}-1-1", 40, (3.0 * (i % 3), 3.0 * (i // 3), 0.5 * i),
                                  1.0, pool_a if i % 2 else pool_b, rng)
                    for i in range(6)], ignore_index=True)
    _n(df, aux, requeue_neighbours=True, candidate_source="delaunay")
    assert _LAST_GATE_STATS["requeued_pairs"] == 0


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def test_seg_defaults_match_main():
    s = load_config().stitch
    assert (s.deltaC_min, s.neighborhood, s.max_merger_depth) == (-0.3, "8", 5)
    assert (s.merged_c_min, s.cell_delta_c_min, s.cumulative_delta_c_min) == (0.0, -0.1, -0.3)
    assert s.mahalanobis_cumulative_delta_c_min is None
    assert s.requeue_neighbours is True
    assert s.rescue_delta_c_floor == -0.2
    assert StitchConfig() == s


def test_noseg_keeps_previous_stitch():
    s = load_config(platform="noseg").stitch
    assert (s.deltaC_min, s.neighborhood, s.max_merger_depth) == (0.03, "8", 3)
    assert (s.merged_c_min, s.cell_delta_c_min, s.cumulative_delta_c_min) == (None, None, None)
    assert s.requeue_neighbours is False
    assert s.rescue_delta_c_floor == -0.2
    assert P._resolve_pipeline_cfg(None, noseg=True).stitch == s


def test_minus_inf_means_off():
    s = StitchConfig(merged_c_min=float("-inf"), cell_delta_c_min=float("-inf"),
                     cumulative_delta_c_min=float("-inf"))
    assert (s.merged_c_min, s.cell_delta_c_min, s.cumulative_delta_c_min) == (None, None, None)


@pytest.mark.parametrize("field,value", [("merged_c_min", 1.5), ("cell_delta_c_min", -2.0),
                                         ("cumulative_delta_c_min", float("nan"))])
def test_guard_values_validated(field, value):
    with pytest.raises(ValueError, match=field):
        StitchConfig(**{field: value})


@pytest.mark.parametrize("nb,ok", [("8", True), ("4", True), ("0", True), ("R2", True),
                                   ("R3", True), ("R0", False), ("Rx", False), ("9", False)])
def test_neighborhood_validated(nb, ok):
    if ok:
        StitchConfig(neighborhood=nb)
    else:
        with pytest.raises(ValueError, match="neighborhood"):
            StitchConfig(neighborhood=nb)


def test_realized_floor_extremes():
    """A floor below every drop lets the whole chain merge; a floor of
    -0.01 blocks every merge, since each one lowers C below its entry C."""
    aux, pools = _three_programs()
    rng = np.random.default_rng(3)
    df = pd.concat([_gauss_entity(f"{k}-1-1", 60, (3.0 * i, 0.0, 0.0), 1.0, pools[i], rng)
                    for i, k in enumerate("abc")], ignore_index=True)
    loose = _n(df, aux, deltaC_min=-0.9, cumulative_delta_c_min=-0.9)
    assert loose == 1                                    # floor loose enough: all merge
    assert _n(df, aux, deltaC_min=-0.9, cumulative_delta_c_min=-0.01) == 3
    assert _LAST_GATE_STATS["merges_total"] == 0
