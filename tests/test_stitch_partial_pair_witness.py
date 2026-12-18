"""Stitch witness floor for pairs of two non-cells (``min_local_tx_partial_pair``).

Two entities that touch through exactly two transcripts each: a floor of 3
blocks the pair, the partial-pair floor of 2 lets two partials merge, and a
pair with a whole cell on one side still needs ``min_local_tx_per_entity``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tracer.config import StitchConfig, load_config
from tracer.stitching import apply_stitching_to_transcripts_memory_efficient
from tests.test_stitch_mahalanobis_rescue import _build_aux_and_pools, _gauss_entity

KW = dict(candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
          dist_threshold=50.0, deltaC_min=-0.3, max_merger_depth=None,
          c_union_bypass=None, mahalanobis_d_rescue=None, show_progress=False,
          min_local_tx_per_entity=3)


def _seam_pair(etype_a="partial", n=40, seed=0):
    """Bodies 12 µm apart (no shared bins); two tx of each side meet in one bin."""
    rng = np.random.default_rng(seed)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    a = _gauss_entity("a-1-1", n, (-8.0, 0.5, 0.5), 0.4, pool_a, rng)
    b = _gauss_entity("b-1-1", n, (8.0, 0.5, 0.5), 0.4, pool_b, rng)
    a.loc[:1, ["x", "y", "z"]] = [[0.5, 0.5, 0.5], [0.7, 0.9, 0.5]]   # a's two seam tx
    b.loc[:1, ["x", "y", "z"]] = [[1.3, 0.5, 0.5], [1.5, 0.9, 0.5]]   # b's two seam tx
    if etype_a == "cell":
        a["tracer_id"], a["_etype"] = "a", "cell"
    return aux, pd.concat([a, b], ignore_index=True)


def _n(df, aux, **kw):
    out, _ = apply_stitching_to_transcripts_memory_efficient(df.copy(), aux=aux, **{**KW, **kw})
    return out["tracer_id"].astype(str).nunique()


def test_two_witnesses_merge_two_partials_only_with_the_partial_floor():
    aux, df = _seam_pair()
    assert _n(df, aux) == 2                                      # floor 3 everywhere
    assert _n(df, aux, min_local_tx_partial_pair=2) == 1         # partial pair at 2
    assert _n(df, aux, min_local_tx_partial_pair=3) == 2


def test_pairs_with_a_whole_cell_keep_the_entity_floor():
    aux, df = _seam_pair(etype_a="cell")
    assert _n(df, aux, min_local_tx_partial_pair=2) == 2         # cell side: still 3
    assert _n(df, aux, min_local_tx_per_entity=2, min_local_tx_partial_pair=2) == 1


def test_partial_floor_alone_turns_witness_tracking_on():
    aux, df = _seam_pair()
    assert _n(df, aux, min_local_tx_per_entity=0, min_local_tx_partial_pair=3) == 2


def test_seg_default_and_noseg_preset():
    assert load_config().stitch.min_local_tx_partial_pair == 2
    assert load_config().stitch.min_local_tx_per_entity == 3
    assert load_config(platform="noseg").stitch.min_local_tx_partial_pair == 3


def test_config_rejects_negative_floor():
    with pytest.raises(ValueError, match="min_local_tx_partial_pair"):
        StitchConfig(min_local_tx_partial_pair=-1)
