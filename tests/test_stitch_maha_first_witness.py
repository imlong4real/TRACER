"""Stitch options promoted to the SEG defaults (2026-12-10).

* ``delta_c_reference``      ΔC against the max of the two sides' C, or
                             their tx-weighted mean;
* ``mahalanobis_score``      Mahalanobis test D ≤ t, or D − ΔC ≤ t;
* ``mahalanobis_first_pass`` every Mahalanobis merge first, then Stitch
                             with the rescue branch off;
* ``merge_order``            Stitch pops by ΔC, or witness fraction + ΔC;
* ``witness_frac_min``       Stitch refuses pairs touching at an edge.

Each is pinned on hand-built entity pairs; NOSEG keeps the old behaviour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tracer.config import StitchConfig, load_config
from tracer.stitching import (
    _LAST_GATE_STATS,
    _c_sep,
    _group_witness,
    _maha_d,
    _merge_witness_maps,
    apply_stitching_to_transcripts_memory_efficient,
)
from tests.test_stitch_mahalanobis_rescue import _build_aux_and_pools, _gauss_entity

# The legacy behaviour at function level; each test switches one option on.
KW = dict(candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
          dist_threshold=10.0, deltaC_min=-0.3, max_merger_depth=None,
          c_union_bypass=None, mahalanobis_d_rescue=None, show_progress=False,
          min_local_tx_per_entity=1)


def _pair(offset=1.0, etype_a="partial", seed=0, n=60):
    """Two fragments, ΔC ≈ -0.18 (accepted at deltaC_min -0.3)."""
    rng = np.random.default_rng(seed)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    a = _gauss_entity("a-1-1", n, (0.0, 0.0, 0.0), 2.0, pool_a, rng)
    b = _gauss_entity("b-1-1", n, (offset, 0.0, 0.0), 2.0, pool_b, rng)
    if etype_a == "cell":
        a["tracer_id"], a["_etype"] = "a", "cell"
    return aux, pd.concat([a, b], ignore_index=True)


def _n(df, aux, **kw):
    out, _ = apply_stitching_to_transcripts_memory_efficient(df.copy(), aux=aux, **{**KW, **kw})
    return out["tracer_id"].astype(str).nunique()


def _D(df):
    xyz = df[["x", "y", "z"]].to_numpy(float)
    lab = df["tracer_id"].astype(str).to_numpy()
    a, b = np.unique(lab)
    return _maha_d(xyz[lab == a], xyz[lab == b])


# --------------------------------------------------------------------------
# ΔC reference
# --------------------------------------------------------------------------
def test_c_sep_max_vs_tx_weighted():
    # sides adjusted by -1/n: 0.9 - 0.1 = 0.8 and 0.4 - 0.2 = 0.2
    assert _c_sep(0.9, 0.4, 10, 5, "max", 1.0, 3.0) == pytest.approx(0.8)
    assert _c_sep(0.9, 0.4, 10, 5, "tx_weighted", 1.0, 3.0) == pytest.approx(0.35)
    # equal weights: the plain mean
    assert _c_sep(0.9, 0.4, 10, 5, "tx_weighted", 2.0, 2.0) == pytest.approx(0.5)


def test_tx_weighted_reference_scores_against_both_sides():
    """A coherent side and a weak one: "max" scores the merge against the
    coherent side only, "tx_weighted" against both, so ΔC is higher."""
    from tracer.stitching import deltaC
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    g = aux["gene_to_idx"]
    ga = np.array([g[x] for x in pool_a])
    gb = np.array([g[x] for x in pool_b[:4]] + [g[pool_a[0]]])
    kw = dict(mode="count", threshold=0.2, metric="pmi")
    d_max = deltaC(ga, gb, aux["W"], **kw)
    d_w = deltaC(ga, gb, aux["W"], **kw, reference="tx_weighted", w_u=10, w_v=30)
    assert d_w > d_max
    # equal to "max" when all weight sits on the more coherent side
    assert deltaC(ga, gb, aux["W"], **kw, reference="tx_weighted", w_u=1, w_v=0) == pytest.approx(d_max)


# --------------------------------------------------------------------------
# Mahalanobis score and first pass
# --------------------------------------------------------------------------
def test_d_minus_dc_needs_a_tighter_d_when_delta_c_is_negative():
    """A cut between D and D − ΔC: the D test rescues the pair, the
    D − ΔC test does not."""
    aux, df = _pair(etype_a="cell")
    D = _D(df)
    t = D + 0.05            # ΔC ≈ -0.18, so D − ΔC ≈ D + 0.18 > t
    strict = dict(deltaC_min=0.03, mahalanobis_d_rescue=t, rescue_delta_c_floor=-0.5)
    assert _n(df, aux, **strict, mahalanobis_score="d") == 1
    assert _n(df, aux, **strict, mahalanobis_score="d_minus_dc") == 2
    assert _n(df, aux, **{**strict, "mahalanobis_d_rescue": D + 0.5},
              mahalanobis_score="d_minus_dc") == 1


def test_first_pass_merges_before_stitch_and_turns_the_rescue_off():
    aux, df = _pair(etype_a="cell")
    kw = dict(deltaC_min=0.03, mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.5,
              mahalanobis_first_pass=True)
    assert _n(df, aux, **kw) == 1
    assert _LAST_GATE_STATS["maha_pass_init_pairs"] == 1
    assert _LAST_GATE_STATS["maha_pass_merges"] == 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 1
    assert _LAST_GATE_STATS["mahalanobis_rescue_checks"] == 0   # no rescue in pass 2
    # pass-1 merges still face the realized-drop floor
    assert _n(df, aux, **kw, cumulative_delta_c_min=-0.01) == 2
    assert _LAST_GATE_STATS["maha_pass_merges"] == 0
    assert _LAST_GATE_STATS["blocked_cumulative_dc"] >= 1


def test_first_pass_is_a_no_op_without_the_rescue():
    aux, df = _pair()
    assert _n(df, aux, mahalanobis_first_pass=True) == 1      # plain Stitch merge
    assert _LAST_GATE_STATS["maha_pass_merges"] == 0
    assert _LAST_GATE_STATS["stitch_pass_init_pairs"] == 0


# --------------------------------------------------------------------------
# Witness fraction
# --------------------------------------------------------------------------
def test_witness_frac_min_blocks_edge_contacts_only():
    aux, df = _pair(offset=1.0)
    assert _n(df, aux, witness_frac_min=0.2) == 1             # enmeshed: merges
    assert _LAST_GATE_STATS["blocked_witness_frac"] == 0
    aux, df = _pair(offset=11.0, n=200)                        # tails touch
    assert _n(df, aux) == 1
    assert _n(df, aux, witness_frac_min=0.2) == 2
    assert _LAST_GATE_STATS["blocked_witness_frac"] >= 1


def test_witness_options_need_witness_counts():
    aux, df = _pair()
    with pytest.warns(UserWarning, match="witness"):
        n = _n(df, aux, min_local_tx_per_entity=0, witness_frac_min=0.9,
               merge_order="witness_frac")
    assert n == 1                                              # both switched off


def test_witness_order_keeps_a_lone_pair_result():
    aux, df = _pair()
    assert _n(df, aux, merge_order="witness_frac") == _n(df, aux) == 1


def test_group_witness_counts_a_shared_bin_once():
    """C touches A1 and A2 through the same bins of its own: once merged,
    A1+A2 must not see C's tx in those bins twice (PR #20 review)."""
    n_tx = np.array([2, 1, 10, 10], dtype=np.int64)    # keys 0,1: C bins; 2: A1; 3: A2
    c_a1 = (frozenset({0, 1}), frozenset({2}))         # (C's bins, A1's bins)
    c_a2 = (frozenset({0, 1}), frozenset({3}))         # same C bins face A2
    assert _group_witness([c_a1], n_tx) == 3           # lone pair: min(3, 10)
    # summing per-pair witnesses gave 3 + 3 = 6: C's 3 tx counted twice
    assert _group_witness([c_a1, c_a2], n_tx) == 3     # min(3, 20)
    c = _merge_witness_maps({"a1": c_a1}, {"a2": c_a2})
    assert _group_witness(c.values(), n_tx) == 3
    m = _merge_witness_maps({"x": c_a1}, {"x": c_a2})  # same neighbour from both
    assert m["x"] == (frozenset({0, 1}), frozenset({2, 3}))
    assert _group_witness([], n_tx) == 0


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def test_seg_defaults_and_noseg_preset():
    s = load_config().stitch
    assert (s.mahalanobis_score, s.mahalanobis_first_pass, s.delta_c_reference,
            s.merge_order, s.witness_frac_min) == ("d_minus_dc", True, "tx_weighted",
                                                   "witness_frac", 0.2)
    assert load_config().phase1.maha_remerge_score == "d_minus_dc"
    assert load_config().rescue.witness_cap == load_config().final_rescue.witness_cap == 10000
    n = load_config(platform="noseg")
    assert (n.stitch.mahalanobis_score, n.stitch.mahalanobis_first_pass,
            n.stitch.delta_c_reference, n.stitch.merge_order,
            n.stitch.witness_frac_min) == ("d", False, "max", "delta_c", None)
    assert n.rescue.witness_cap == n.final_rescue.witness_cap == 3


@pytest.mark.parametrize("field,value", [("mahalanobis_score", "D"),
                                         ("delta_c_reference", "mean"),
                                         ("merge_order", "witness"),
                                         ("witness_frac_min", 1.5),
                                         ("witness_frac_min", -0.1)])
def test_config_rejects_bad_values(field, value):
    with pytest.raises(ValueError, match=field):
        StitchConfig(**{field: value})


def test_witness_frac_min_zero_means_off():
    assert StitchConfig(witness_frac_min=0.0).witness_frac_min is None
