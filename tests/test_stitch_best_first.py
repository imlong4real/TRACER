"""Stitch merges best-first on CURRENT ΔC (2026-11-26).

A heap entry carries the ΔC of its pair at push time. When it is popped,
ΔC is recomputed for the current groups. If it has fallen, the pair goes
back on the heap under the new value instead of merging: otherwise a stale
score decides the merge while better pairs are still waiting.

Fixture: piece P sits between cells A and B and at first fits A a little
better. Partial X, next to A only, merges into A first and brings genes
that conflict with P. P then fits B better than the grown A, and must go
to B. Without the reinsert, the stale (A, P) entry pops first and P joins A.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tracer.stitching import (
    _LAST_GATE_STATS,
    apply_stitching_to_transcripts_memory_efficient,
)
from tests.test_stitch_mahalanobis_rescue import _build_aux_and_pools, _gauss_entity

KW = dict(candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
          dist_threshold=10.0, deltaC_min=-0.9, max_merger_depth=None,
          c_union_bypass=None, mahalanobis_d_rescue=None, show_progress=False)


def _competing_cells(seed=0):
    # gene groups: shared core C, cell-specific a / b, piece-specific p, X-specific x
    sizes = {"C": 5, "a": 3, "b": 3, "p": 2, "x": 5}
    genes, idx = [], {}
    for k, n in sizes.items():
        idx[k] = list(range(len(genes), len(genes) + n))
        genes += [f"{k}{i}" for i in range(n)]
    W = np.full((len(genes),) * 2, -0.3, dtype=np.float32)

    def setw(g1, g2, v):
        for i in idx[g1]:
            for j in idx[g2]:
                W[i, j] = W[j, i] = v

    for g1, g2 in [("C", "C"), ("C", "a"), ("C", "b"), ("C", "p"), ("a", "a"), ("b", "b"),
                   ("p", "p"), ("a", "p"), ("b", "p"), ("x", "x"), ("x", "a"), ("x", "C")]:
        setw(g1, g2, 0.6)
    setw("x", "p", -0.9)                                   # X's genes conflict with P's
    W[idx["b"][0], idx["p"]] = W[idx["p"], idx["b"][0]] = -0.3   # B fits P a little worse than A
    np.fill_diagonal(W, np.nan)
    aux = {"W": W, "gene_to_idx": {g: i for i, g in enumerate(genes)}}

    rng = np.random.default_rng(seed)

    def ent(label, etype, centre, groups, n=60):
        pool = [genes[i] for g in groups for i in idx[g]]
        e = _gauss_entity(label, n, centre, 0.7, pool, rng)
        e["_etype"] = etype
        return e

    df = pd.concat([ent("A", "cell", (0.0, 0.0, 0.0), "Ca"),
                    ent("P-1-1", "partial", (3.5, 0.0, 0.0), "Cp"),
                    ent("B", "cell", (7.0, 0.0, 0.0), "Cb"),
                    ent("X-1-1", "partial", (-3.5, 0.0, 0.0), "ax")], ignore_index=True)
    return aux, df


def _labels(df, aux, **kw):
    out, _ = apply_stitching_to_transcripts_memory_efficient(df.copy(), aux=aux, **{**KW, **kw})
    return out.groupby(df["tracer_id"].values)["tracer_id"].first().to_dict()


@pytest.mark.parametrize("requeue", [False, True])
def test_piece_goes_to_the_cell_it_fits_now(requeue):
    aux, df = _competing_cells()
    lab = _labels(df, aux, requeue_neighbours=requeue)
    assert lab["X-1-1"] == "A"            # X joins A first (best ΔC on the heap)
    assert lab["P-1-1"] == "B"            # P then fits B better than the grown A
    assert _LAST_GATE_STATS["reinserted_stale"] >= 1
    assert _LAST_GATE_STATS["merges_total"] == 2


def test_nothing_stale_nothing_reinserted():
    """Two entities: no group changes between push and pop, so no reinsert."""
    rng = np.random.default_rng(0)
    aux, pool_a, pool_b = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    df = pd.concat([_gauss_entity("a-1-1", 60, (0.0, 0.0, 0.0), 2.0, pool_a, rng),
                    _gauss_entity("b-1-1", 60, (1.0, 0.0, 0.0), 2.0, pool_b, rng)],
                   ignore_index=True)
    lab = _labels(df, aux, deltaC_min=-0.3)
    assert len(set(lab.values())) == 1
    assert _LAST_GATE_STATS["reinserted_stale"] == 0


@pytest.mark.parametrize("requeue", [False, True])
def test_many_reinserts_still_terminate(requeue):
    """Five copies of the competing-cells layout, far apart: several
    reinserts in one run. The loop ends, every piece still goes to the cell
    it fits now, and reinserts stay below the pairs ever pushed."""
    parts = []
    for k in range(5):
        aux, df = _competing_cells(seed=k)
        df["y"] += 40.0 * k
        df["tracer_id"] = df["tracer_id"].map(
            lambda t: f"{t}{k}" if t in ("A", "B") else t.replace("-1-1", f"{k}-1-1"))
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    lab = _labels(df, aux, requeue_neighbours=requeue)
    s = dict(_LAST_GATE_STATS)
    for k in range(5):
        assert lab[f"P{k}-1-1"] == f"B{k}"
    assert s["reinserted_stale"] >= 5
    assert s["merges_total"] == 10
    n = df["tracer_id"].nunique()
    assert s["reinserted_stale"] <= n * (n - 1) // 2 + s["requeued_pairs"]
