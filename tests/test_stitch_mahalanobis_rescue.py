"""Tests for the Mahalanobis-D RESCUE in Stitch.

The rescue overrides a ΔC reject when:
    rescue_delta_c_floor < ΔC < 0   AND   D ≤ mahalanobis_d_rescue

i.e. when composition borderline-rejects but the two tx clouds are
geometrically enmeshed (low Maha D ⇒ one cell with anti-correlated
sub-programs, not two distinct cells). The ΔC floor protects against
fusing engulfment doublets where composition rejects strongly.

Canonical cases (DESIGN doc):
  EMT cell, ΔC = −0.18, D = 0.0    → ACCEPT via rescue
  jikammne doublet, ΔC = −0.49, D = 0.5  → REJECT (ΔC ≤ floor)
  jiecahje CAF+TAM, ΔC ≪ 0, D = 1.59     → REJECT (ΔC ≤ floor AND D too high)
  Two adjacent M2 macrophages, ΔC = +0.05, D = 2.0 → ACCEPT (ΔC ≥ 0; rescue logic doesn't apply)
  Same-cell fragment rejoin, ΔC = +0.5, D = 0.3 → ACCEPT (ΔC ≥ 0)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tracer.config import StitchConfig
from tracer.stitching import (
    _LAST_GATE_STATS,
    apply_stitching_to_transcripts_memory_efficient,
)


# ---------------------------------------------------------------------
# Helpers — partial-overlap gene panels giving tunable ΔC.
#
# Two entities A and B share a fraction of their gene panels. The PMI
# matrix is +0.6 within either program (block A and block B), and
# `cross` between cross-program genes. Tunable ΔC:
#
#   overlap=0.70, cross=-0.3   → ΔC ≈ -0.18 (in EMT rescue zone)
#   overlap=0.50, cross=-0.40  → ΔC ≈ -0.426 (below default floor -0.2)
#   overlap=0.95, cross=+0.30  → ΔC ≈ +0.050 (positive zone)
# ---------------------------------------------------------------------

def _build_aux_and_pools(prog_size: int = 10,
                        overlap_frac: float = 0.70,
                        cross: float = 0.0,
                        within: float = 0.6) -> tuple[dict, list, list]:
    """Build the PMI aux and per-entity gene pools.

    Returns (aux, pool_A, pool_B) where pool_X is the list of gene
    names entity X should draw transcripts from.
    """
    shared = int(round(overlap_frac * prog_size))
    unique_a = prog_size - shared
    unique_b = prog_size - shared
    G = unique_a + shared + unique_b
    # Layout: [unique_a | shared | unique_b]
    genes = [f"G{i:03d}" for i in range(G)]
    a_idx = list(range(0, unique_a + shared))
    b_idx = list(range(unique_a, unique_a + shared + unique_b))
    pool_A = [genes[i] for i in a_idx]
    pool_B = [genes[i] for i in b_idx]

    W = np.full((G, G), float(cross), dtype=np.float32)
    for i in a_idx:
        W[i, a_idx] = within
    for i in b_idx:
        W[i, b_idx] = within
    np.fill_diagonal(W, np.nan)
    g2i = {g: i for i, g in enumerate(genes)}
    aux = {"W": W, "gene_to_idx": g2i}
    return aux, pool_A, pool_B


def _gauss_entity(label: str, n: int, center, sigma, gene_pool, rng):
    """Build a transcript-level fragment for one entity (etype=partial,
    so two of them are stitch-eligible — Stitch refuses to merge two
    cells)."""
    pts = rng.normal(loc=center, scale=sigma, size=(n, 3))
    return pd.DataFrame({
        "transcript_id": np.arange(n) + rng.integers(0, 10_000_000),
        "tracer_id": [label] * n,
        # Force at least one of each gene in the pool so the entity's
        # gene-set is exactly the pool (rather than an RNG subsample).
        "feature_name": (
            list(gene_pool)
            + list(rng.choice(gene_pool, size=max(0, n - len(gene_pool))))
        )[:n],
        "x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2],
        "_etype": ["partial"] * n,
    })


# ---------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------

def test_config_default_ships_on():
    """Default Stitch Mahalanobis-D rescue ships at D=1.0."""
    cfg = StitchConfig()
    assert cfg.mahalanobis_d_rescue == 1.0
    assert cfg.rescue_delta_c_floor == -0.5


def test_config_can_disable():
    """Setting mahalanobis_d_rescue to None disables the rescue (back-compat)."""
    cfg = StitchConfig(mahalanobis_d_rescue=None)
    assert cfg.mahalanobis_d_rescue is None


def test_config_validates_positive():
    with pytest.raises(ValueError):
        StitchConfig(mahalanobis_d_rescue=0.0)
    with pytest.raises(ValueError):
        StitchConfig(mahalanobis_d_rescue=-1.0)
    # > 0 ok
    StitchConfig(mahalanobis_d_rescue=1e-6)
    StitchConfig(mahalanobis_d_rescue=1.0)
    StitchConfig(mahalanobis_d_rescue=None)


def test_config_floor_must_be_nonpositive():
    # Positive floor not allowed (rescue zone is ΔC < 0 by definition)
    with pytest.raises(ValueError):
        StitchConfig(rescue_delta_c_floor=0.5)
    # Zero is fine (edge)
    StitchConfig(rescue_delta_c_floor=0.0)
    # Negative is fine
    StitchConfig(rescue_delta_c_floor=-0.5)
    # Non-finite rejected
    with pytest.raises(ValueError):
        StitchConfig(rescue_delta_c_floor=float("nan"))
    with pytest.raises(ValueError):
        StitchConfig(rescue_delta_c_floor=float("-inf"))


# ---------------------------------------------------------------------
# EMT proxy — concentric clouds, borderline-negative ΔC (in band).
# Without rescue: split. With rescue: merge.
# ---------------------------------------------------------------------

def test_emt_concentric_rescue_fires():
    """Two concentric clouds (D ≈ 0) with overlap=0.70 / cross=-0.3 →
    ΔC ≈ -0.18 (in (-0.2, 0)). Without rescue → split; with rescue
    (d=1.0) → merge."""
    rng = np.random.default_rng(0)
    aux, pool_A, pool_B = _build_aux_and_pools(
        prog_size=10, overlap_frac=0.70, cross=-0.3,
    )

    a = _gauss_entity("a-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_A, rng=rng)
    b = _gauss_entity("b-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_B, rng=rng)
    df = pd.concat([a, b], ignore_index=True)

    common_kwargs = dict(
        candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
        dist_threshold=10.0,
        deltaC_min=0.03,
        max_merger_depth=None,
        c_union_bypass=None,    # disable bypass so only ΔC/rescue decides
        show_progress=False,
    )

    # WITHOUT rescue → 2 entities.
    df_off, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux, **common_kwargs,
    )
    n_off = df_off["tracer_id"].astype(str).nunique()
    assert n_off == 2, (
        f"Without rescue, ΔC in (-0.2, 0) should keep them split; "
        f"got n_ent={n_off}, stats={dict(_LAST_GATE_STATS)}"
    )
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) == 0
    assert _LAST_GATE_STATS.get("mahalanobis_rescue_checks", 0) == 0

    # WITH rescue at d=1.0 (concentric → D ≈ 0 ≤ 1.0; ΔC in band).
    df_on, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux,
        mahalanobis_d_rescue=1.0,
        rescue_delta_c_floor=-0.2,
        **common_kwargs,
    )
    n_on = df_on["tracer_id"].astype(str).nunique()
    assert n_on == 1, (
        f"With Maha rescue (D≈0 ≤ 1.0, ΔC in rescue band), the "
        f"EMT-like merger should fire; got n_ent={n_on}, "
        f"stats={dict(_LAST_GATE_STATS)}"
    )
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) >= 1


# ---------------------------------------------------------------------
# Engulfment proxy — strongly-negative ΔC, low D.
# The -0.2 floor (pre-2026-11-24 default; still the NOSEG preset) protects
# this ΔC ≈ -0.43 pair → no rescue. The current -0.5 default does NOT:
# see test_engulfment_doublet_protected_by_default_floor for a pair that
# the default does keep apart.
# Permissive floor (-1.0) would rescue — confirms the floor is what
# protects, not some other mechanism.
# ---------------------------------------------------------------------

def test_engulfment_doublet_protected_by_floor():
    """overlap=0.50 / cross=-0.4 → ΔC ≈ -0.426 (well below -0.2 floor).
    Concentric → D low. Default floor → split; permissive floor → merge."""
    rng = np.random.default_rng(1)
    aux, pool_A, pool_B = _build_aux_and_pools(
        prog_size=10, overlap_frac=0.50, cross=-0.4,
    )

    a = _gauss_entity("a-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_A, rng=rng)
    b = _gauss_entity("b-1-1", 60, center=(0.3, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_B, rng=rng)
    df = pd.concat([a, b], ignore_index=True)

    common_kwargs = dict(
        candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
        dist_threshold=10.0,
        deltaC_min=0.03,
        max_merger_depth=None,
        c_union_bypass=None,
        show_progress=False,
        mahalanobis_d_rescue=1.0,
    )

    # -0.2 floor → ΔC ≈ -0.4 below floor → no rescue.
    df_floor, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux,
        rescue_delta_c_floor=-0.2,
        **common_kwargs,
    )
    n_floor = df_floor["tracer_id"].astype(str).nunique()
    assert n_floor == 2, (
        f"With ΔC well below the -0.2 floor, the rescue must not fire; "
        f"got n_ent={n_floor}, stats={dict(_LAST_GATE_STATS)}"
    )
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) == 0

    # Permissive floor (-1.0) → ΔC ≈ -0.4 now in band AND D low → rescue.
    df_loose, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux,
        rescue_delta_c_floor=-1.0,
        **common_kwargs,
    )
    n_loose = df_loose["tracer_id"].astype(str).nunique()
    assert n_loose == 1, (
        f"Permissive floor (-1.0) should let the rescue fire on this "
        f"low-D pair; got n_ent={n_loose}, stats={dict(_LAST_GATE_STATS)}"
    )
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) >= 1


def _concentric_pair(overlap, cross, seed=1, a_etype="partial"):
    rng = np.random.default_rng(seed)
    aux, pool_A, pool_B = _build_aux_and_pools(prog_size=10, overlap_frac=overlap, cross=cross)
    a = _gauss_entity("a-1-1", 60, (0.0, 0.0, 0.0), 2.0, pool_A, rng)
    b = _gauss_entity("b-1-1", 60, (0.3, 0.0, 0.0), 2.0, pool_B, rng)
    a["_etype"] = a_etype
    return aux, pd.concat([a, b], ignore_index=True)


_RESCUE_KW = dict(candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
                  dist_threshold=10.0, deltaC_min=0.03, max_merger_depth=None,
                  c_union_bypass=None, show_progress=False, mahalanobis_d_rescue=1.0)


def test_engulfment_doublet_protected_by_default_floor():
    """At the shipped floor (StitchConfig default), a concentric pair whose
    composition conflict is below the floor stays split, and only the
    floor keeps it apart (a permissive floor merges it)."""
    floor = StitchConfig().rescue_delta_c_floor
    aux, df = _concentric_pair(overlap=0.3, cross=-0.6)
    out, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux, rescue_delta_c_floor=floor, **_RESCUE_KW)
    assert out["tracer_id"].astype(str).nunique() == 2
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) == 0
    out, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux, rescue_delta_c_floor=-1.0, **_RESCUE_KW)
    assert out["tracer_id"].astype(str).nunique() == 1


@pytest.mark.parametrize("overlap,cross", [(0.70, -0.3),    # ΔC ≈ -0.18
                                           (0.95, 0.30)])   # ΔC ≈ +0.05
def test_rescue_monotone_in_delta_c(overlap, cross):
    """Same geometry (concentric, D low), whole cell on one side, and a cell
    guard (0.1) that blocks both pairs. The rescue admits both: a pair with
    weaker composition conflict is never rejected where a stronger one
    merges."""
    aux, df = _concentric_pair(overlap, cross, a_etype="cell")
    out, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux, rescue_delta_c_floor=-0.5, cell_delta_c_min=0.1, **_RESCUE_KW)
    assert out["tracer_id"].astype(str).nunique() == 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 1


def test_maha_d_separate_z_planes_is_infinite():
    """Two single-plane clouds on different z planes (MERFISH / CosMx): the
    z gap is a real separation with zero spread, so D is inf, not the xy D."""
    from tracer.stitching import _maha_d
    rng = np.random.default_rng(0)
    xy_a, xy_b = rng.normal(0, 1, (40, 2)), rng.normal(0.2, 1, (40, 2))
    a = np.column_stack([xy_a, np.full(40, 1.5)])
    b = np.column_stack([xy_b, np.full(40, 3.0)])
    assert _maha_d(a, b) == float("inf")
    b_same = np.column_stack([xy_b, np.full(40, 1.5)])
    assert _maha_d(a, b_same) == pytest.approx(_maha_d(xy_a, xy_b))


def test_rescue_off_across_z_planes():
    """Concentric in xy, each entity on its own z plane: no rescue."""
    aux, df = _concentric_pair(overlap=0.70, cross=-0.3)
    df["z"] = np.where(df["tracer_id"] == "a-1-1", 1.5, 3.0)
    apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux, rescue_delta_c_floor=-0.5,
        **{**_RESCUE_KW, "G_z": 5.0})
    assert _LAST_GATE_STATS["mahalanobis_rescue_checks"] >= 1   # rescue was tried
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) == 0


# ---------------------------------------------------------------------
# Side-by-side proxy — high D, borderline ΔC. Rescue must NOT fire.
# ---------------------------------------------------------------------

def test_side_by_side_blocked_by_high_d():
    """ΔC borderline (in (-0.2, 0)), but D is large because clouds are
    offset. Rescue must NOT fire (D > threshold)."""
    rng = np.random.default_rng(2)
    aux, pool_A, pool_B = _build_aux_and_pools(
        prog_size=10, overlap_frac=0.70, cross=-0.3,
    )

    # Side-by-side along x: offset 6 µm, tight σ → D large.
    a = _gauss_entity("a-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=1.0, gene_pool=pool_A, rng=rng)
    b = _gauss_entity("b-1-1", 60, center=(6.0, 0.0, 0.0),
                      sigma=1.0, gene_pool=pool_B, rng=rng)
    df = pd.concat([a, b], ignore_index=True)

    df_strict, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux,
        candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
        dist_threshold=10.0,
        deltaC_min=0.03,
        max_merger_depth=None,
        c_union_bypass=None,
        show_progress=False,
        mahalanobis_d_rescue=1.0,       # strict
        rescue_delta_c_floor=-0.2,
    )
    n_strict = df_strict["tracer_id"].astype(str).nunique()
    assert n_strict == 2, (
        f"Side-by-side clouds (high D) should not rescue; got "
        f"n_ent={n_strict}, stats={dict(_LAST_GATE_STATS)}"
    )
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) == 0


# ---------------------------------------------------------------------
# Positive ΔC — composition decides; rescue logic does not apply.
# ---------------------------------------------------------------------

def test_positive_delta_c_accepts_independent_of_d():
    """ΔC ≥ 0 → composition accepts. Rescue must not even be consulted,
    regardless of D."""
    rng = np.random.default_rng(3)
    # Use overlap 0.95 / cross +0.30 → ΔC ≈ +0.05.
    aux, pool_A, pool_B = _build_aux_and_pools(
        prog_size=10, overlap_frac=0.95, cross=0.30,
    )

    # Spatially well-separated → D would be high if consulted.
    a = _gauss_entity("a-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=1.0, gene_pool=pool_A, rng=rng)
    b = _gauss_entity("b-1-1", 60, center=(5.0, 0.0, 0.0),
                      sigma=1.0, gene_pool=pool_B, rng=rng)
    df = pd.concat([a, b], ignore_index=True)

    df_out, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux,
        candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
        dist_threshold=10.0,
        deltaC_min=0.03,
        max_merger_depth=None,
        c_union_bypass=None,
        show_progress=False,
        mahalanobis_d_rescue=1.0,
        rescue_delta_c_floor=-0.2,
    )
    n_out = df_out["tracer_id"].astype(str).nunique()
    assert n_out == 1, (
        f"Positive ΔC should accept regardless of D; got n_ent={n_out}, "
        f"stats={dict(_LAST_GATE_STATS)}"
    )
    # Rescue must not have been consulted (positive zone bypasses it).
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) == 0


def test_default_none_does_not_invoke_rescue():
    """With mahalanobis_d_rescue=None (default), the rescue check is
    never invoked. Guards back-compat."""
    rng = np.random.default_rng(4)
    aux, pool_A, pool_B = _build_aux_and_pools(
        prog_size=10, overlap_frac=0.70, cross=-0.3,
    )
    a = _gauss_entity("a-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_A, rng=rng)
    b = _gauss_entity("b-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_B, rng=rng)
    df = pd.concat([a, b], ignore_index=True)
    apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux,
        candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
        dist_threshold=10.0,
        deltaC_min=0.03,
        max_merger_depth=None,
        c_union_bypass=None,
        show_progress=False,
        # mahalanobis_d_rescue not passed → defaults to None
    )
    assert _LAST_GATE_STATS.get("mahalanobis_rescues", 0) == 0
    assert _LAST_GATE_STATS.get("mahalanobis_rescue_checks", 0) == 0


# ---------------------------------------------------------------------
# Post-merge _etype homogenization in Stitch (the original Long bug)
# ---------------------------------------------------------------------

def test_stitch_homogenizes_merged_etype():
    """Merging a cell with a partial yields a stitched label whose rows
    share a single `_etype` (cell wins). Reproduces the failure mode
    where a heterogeneous merged entity makes `groupby.first()`
    non-deterministic and bypasses the cell-cell merge gate."""
    from tracer._etype import ETYPE_DTYPE
    rng = np.random.default_rng(0)
    aux, pool_A, pool_B = _build_aux_and_pools(
        prog_size=10, overlap_frac=0.70, cross=-0.3,
    )
    a = _gauss_entity("a-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_A, rng=rng)
    b = _gauss_entity("b-1-1", 60, center=(0.0, 0.0, 0.0),
                      sigma=2.0, gene_pool=pool_B, rng=rng)
    a["_etype"] = "cell"   # A is a cell; B keeps the default "partial"
    df = pd.concat([a, b], ignore_index=True)
    df["_etype"] = df["_etype"].astype(ETYPE_DTYPE)

    df_on, _ = apply_stitching_to_transcripts_memory_efficient(
        df.copy(), aux=aux,
        mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.2,
        candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
        dist_threshold=10.0, deltaC_min=0.03, max_merger_depth=None,
        c_union_bypass=None, show_progress=False,
    )
    lab = df_on["tracer_id"].astype(str)
    assert lab.nunique() == 1, (
        f"cell+partial should merge into one entity; got n={lab.nunique()}"
    )
    per_label = df_on.groupby(lab)["_etype"].agg(lambda s: set(s.astype(str)))
    assert per_label.iloc[0] == {"cell"}, (
        f"merged _etype not homogenized: {per_label.iloc[0]}"
    )


# ---------------------------------------------------------------------
# Flat data (Visium HD: every bin at z = 0). The rescue reads "the two
# clouds share one volume" as evidence for one cell. With z collapsed,
# two cells stacked in the section thickness look the same as one cell
# with two programs, so D carries no evidence and the rescue is off.
# _maha_d itself still drops a constant axis for pairs inside a 3D section.
# ---------------------------------------------------------------------

def test_maha_d_drops_constant_axes():
    from tracer.stitching import _maha_d
    rng = np.random.default_rng(0)
    a2, b2 = rng.normal(0, 1, (40, 2)), rng.normal(0.5, 1, (40, 2))
    a3 = np.column_stack([a2, np.zeros(40)])
    b3 = np.column_stack([b2, np.zeros(40)])
    assert np.isfinite(_maha_d(a3, b3))
    assert _maha_d(a3, b3) == pytest.approx(_maha_d(a2, b2))
    assert np.isnan(_maha_d(np.zeros((5, 3)), np.zeros((5, 3))))   # nothing varies


def _emt_pair(rng, z=None):
    aux, pool_A, pool_B = _build_aux_and_pools(prog_size=10, overlap_frac=0.70, cross=-0.3)
    a = _gauss_entity("a-1-1", 60, (0.0, 0.0, 0.0), 2.0, pool_A, rng)
    b = _gauss_entity("b-1-1", 60, (0.0, 0.0, 0.0), 2.0, pool_B, rng)
    df = pd.concat([a, b], ignore_index=True)
    if z is not None:
        df = df.assign(z=z)
    return aux, df


def _stitch_concentric(df, aux, **kw):
    out, _ = apply_stitching_to_transcripts_memory_efficient(
        df, aux=aux, candidate_source="grid", G=2.0, G_z=2.0, z_neighbor_depth=1,
        dist_threshold=10.0, deltaC_min=0.03, max_merger_depth=None, c_union_bypass=None,
        show_progress=False, mahalanobis_d_rescue=1.0, rescue_delta_c_floor=-0.5, **kw,
    )
    return out


def test_rescue_off_on_flat_data():
    """The concentric EMT-like pair from test_emt_concentric_rescue_fires,
    flattened to z = 0: no z, no rescue, so the pair stays apart."""
    aux, df = _emt_pair(np.random.default_rng(0), z=0.0)
    out = _stitch_concentric(df, aux)
    assert out["tracer_id"].astype(str).nunique() == 2
    assert _LAST_GATE_STATS["merges_via_maha"] == 0
    assert _LAST_GATE_STATS["mahalanobis_rescue_checks"] == 0
    assert _LAST_GATE_STATS["mahalanobis_off_no_z"] == 1


def test_rescue_off_when_use_3d_false():
    """Coordinates passed as x, y only: z is unknown, so the rescue is off
    even though the input has a z column with spread."""
    aux, df = _emt_pair(np.random.default_rng(0))
    out = _stitch_concentric(df, aux, use_3d=False)
    assert out["tracer_id"].astype(str).nunique() == 2
    assert _LAST_GATE_STATS["merges_via_maha"] == 0
    assert _LAST_GATE_STATS["mahalanobis_off_no_z"] == 1


def test_rescue_still_fires_in_3d():
    """Same pair with real z spread: the rescue is on and merges it."""
    aux, df = _emt_pair(np.random.default_rng(0))
    out = _stitch_concentric(df, aux)
    assert out["tracer_id"].astype(str).nunique() == 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 1
    assert _LAST_GATE_STATS["mahalanobis_off_no_z"] == 0


def test_2d_rule_fires_on_flat_data():
    """With `mahalanobis_2d_score_max` set, flat data uses D − ΔC ≤ max
    instead of switching off; the concentric pair (D ≈ 0) is rescued."""
    aux, df = _emt_pair(np.random.default_rng(0), z=0.0)
    out = _stitch_concentric(df, aux, mahalanobis_2d_score_max=0.66)
    assert out["tracer_id"].astype(str).nunique() == 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 1
    assert _LAST_GATE_STATS["mahalanobis_2d_rule"] == 1
    assert _LAST_GATE_STATS["mahalanobis_off_no_z"] == 0


def test_2d_rule_charges_delta_c():
    """The 2D rule adds −ΔC to D: a max below −ΔC refuses the same pair,
    though D alone would pass the 3D cut."""
    aux, df = _emt_pair(np.random.default_rng(0), z=0.0)
    out = _stitch_concentric(df, aux, mahalanobis_2d_score_max=0.01)
    assert out["tracer_id"].astype(str).nunique() == 2
    assert _LAST_GATE_STATS["mahalanobis_rescue_checks"] >= 1
    assert _LAST_GATE_STATS["merges_via_maha"] == 0
    assert _LAST_GATE_STATS["mahalanobis_2d_rule"] == 1


def test_2d_rule_when_use_3d_false():
    """x, y only: the 2D rule applies even though the z column has spread."""
    aux, df = _emt_pair(np.random.default_rng(0))
    out = _stitch_concentric(df, aux, use_3d=False, mahalanobis_2d_score_max=0.66)
    assert out["tracer_id"].astype(str).nunique() == 1
    assert _LAST_GATE_STATS["mahalanobis_2d_rule"] == 1


def test_2d_rule_unused_in_3d():
    """With real z the 3D cut decides; the 2D max is ignored."""
    aux, df = _emt_pair(np.random.default_rng(0))
    out = _stitch_concentric(df, aux, mahalanobis_2d_score_max=0.01)
    assert out["tracer_id"].astype(str).nunique() == 1
    assert _LAST_GATE_STATS["mahalanobis_2d_rule"] == 0


def test_2d_rule_config_default():
    from tracer.config import Phase1Config, StitchConfig
    assert StitchConfig().mahalanobis_2d_score_max == 0.66
    assert Phase1Config().maha_remerge_2d_score_max == 0.66
    with pytest.raises(ValueError):
        StitchConfig(mahalanobis_2d_score_max=0.0)
    with pytest.raises(ValueError):
        Phase1Config(maha_remerge_2d_score_max=-1.0)
