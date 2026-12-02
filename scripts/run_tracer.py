#!/usr/bin/env python3
"""Slim TRACER runner: standardized transcripts + NPMI panel → refined transcripts.

This is the production entry point introduced in the 2026-05-27 refactor.
Replaces the previous kitchen-sink ``run_tracer.py`` (kept as
``scripts/run_tracer_legacy.py`` for reference). The new script does ONE thing:
load inputs, run the canonical TRACER pipeline, write the standard outputs.

What this script DOES:
    - Load a standardized transcripts parquet (produced by preprocess_xenium.py).
    - Load an NPMI panel csv(.gz) (produced by build_npmi_from_scrna.py).
    - Load + override platform config (tracer.config.load_config).
    - Run ``tracer.pipeline.run_segmented_pipeline``.
    - Compute per-cell purity/conflict via tracer.metrics.
    - Emit:
        outputs/transcripts_tracer_refined.parquet
        outputs/cell_by_gene_tracer.h5ad
        outputs/cell_scores.tsv.gz
        run_summary.md
        runtime_memory.json
        config_receipt.json

What this script DOES NOT DO:
    - Compute NPMI (use scripts/build_npmi_from_scrna.py).
    - Run ovrlpy (use scripts/run_ovrlpy.py).
    - Run RCTD (use scripts/run_rctd.R).
    - Label transfer (use scripts/label_transfer_spatial.py).
    - Compute benchmark metrics (use scripts/get_metric.py).

These were the responsibilities of the legacy script. Each is now a
separate, composable module.

EXAMPLE
=======
::

    python scripts/run_tracer.py \\
      --transcripts datasets/lung_cancer_xenium_10x/filtered_df.parquet \\
      --npmi results/reference_npmi/lung_cancer_npmi.csv.gz \\
      --pmi-threshold 0.2 \\
      --platform xenium \\
      --outdir results/tracer/lung_xenium \\
      --sample-name lung_xenium --seed 1

Coordinates are converted ONCE into microns at load, per the declared input
units ([coordinates] / --xy-units ...; default: already microns). CosMx
flat-file coordinates are pixels and z-plane indices; declare them with the
calibration of YOUR run (the values below are placeholders)::

    python scripts/run_tracer.py ... --platform cosmx \\
      --xy-units px --um-per-px <um/px> --z-units plane --z-step-um <um>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import resource
import socket
import subprocess
import sys
import time
import platform as _platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrap — let the script run from any cwd.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _g_z_um_arg(value: str):
    """argparse type for --g-z-um: a positive float or the string 'auto'."""
    if value.strip().lower() == "auto":
        return "auto"
    try:
        f = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--g-z-um must be a positive float or 'auto'; got {value!r}"
        )
    if f <= 0:
        raise argparse.ArgumentTypeError(
            f"--g-z-um must be > 0 (or 'auto'); got {f}"
        )
    return f


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--transcripts", required=True, type=Path,
                   help="Standardized transcripts parquet from preprocess_xenium.py.")
    p.add_argument("--npmi", required=True, type=Path,
                   help="NPMI panel csv(.gz) from build_npmi_from_scrna.py.")
    p.add_argument("--pmi-threshold", type=float, default=None,
                   help="Override the in-pipeline PMI threshold (default: from "
                        "platform/user config).")
    p.add_argument("--platform", default="xenium",
                   help="Platform preset name (matches src/tracer/configs/platforms/<name>.toml). "
                        "Built-ins include xenium, atera, cosmx, merfish, noseg.")
    p.add_argument("--g-z-um", default=None, type=_g_z_um_arg,
                   help="Override the z-bin size (µm). Accepts a positive float, or "
                        "'auto' to derive it from the observed z-plane spacing. "
                        "Precedence: this flag > user config > platform preset > default.")
    p.add_argument("--defaults-config", type=Path, default=None,
                   help="Documentation/provenance — currently informational.")
    p.add_argument("--platform-config", type=Path, default=None,
                   help="Documentation/provenance — currently informational.")
    p.add_argument("--user-config", type=Path, default=None,
                   help="Optional user-override TOML on top of defaults+platform.")
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--sample-name", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--min-tx-per-cell-for-scores", type=int, default=5,
                   help="Min transcripts/cell for cell-level purity/conflict scoring.")
    p.add_argument("--tau", type=float, default=None,
                   help="Purity/conflict coherence threshold. Default: auto by "
                        "metric (0.2 for a PMI panel = PMI_THR; 0.05 for a bounded "
                        "NPMI panel). Pass a float to override.")
    p.add_argument("--score-mode", choices=["count", "magnitude"], default="count",
                   help="Per-cell scoring: 'count' (default; bounded, PMI-safe, "
                        "matches the pipeline coherence) or 'magnitude' "
                        "(strength-weighted ReLU; opt in deliberately).")
    p.add_argument("--overwrite", action="store_true",
                   help="If outdir exists, overwrite contents.")
    from tracer.units import add_coordinate_args
    add_coordinate_args(p)
    return p


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(outdir: Path) -> logging.Logger:
    outdir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        fmt="%(asctime)s %(levelname)-7s %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("run_tracer")
    log.setLevel(logging.INFO)
    log.propagate = False
    if log.handlers:
        return log
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    fh = logging.FileHandler(outdir / "run.log", mode="a"); fh.setFormatter(fmt)
    log.addHandler(sh); log.addHandler(fh)
    return log


def file_sha1(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Runtime accounting
# ---------------------------------------------------------------------------
@dataclass
class StageTime:
    name: str
    seconds: float
    peak_rss_gb: float


class Timer:
    def __init__(self, log: logging.Logger):
        self.log = log
        self.stages: list[StageTime] = []

    def time(self, name: str):
        return _StageCtx(name, self.log, self)


class _StageCtx:
    def __init__(self, name: str, log: logging.Logger, timer: Timer):
        self.name = name; self.log = log; self.timer = timer; self.t0 = 0.0
    def __enter__(self):
        self.t0 = time.perf_counter()
        self.log.info("[stage start] %s", self.name)
        return self
    def __exit__(self, *exc):
        secs = time.perf_counter() - self.t0
        rss = _rss_gb()
        self.timer.stages.append(StageTime(self.name, secs, rss))
        self.log.info("[stage done]  %s — %.2fs  peak_rss=%.2f GB",
                      self.name, secs, rss)


def _rss_gb() -> float:
    try:
        import psutil
        return float(psutil.Process().memory_info().rss) / (1024 ** 3)
    except Exception:
        try:
            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return (r if sys.platform == "darwin" else r * 1024) / (1024 ** 3)
        except Exception:
            return float("nan")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_transcripts(path: Path, log: logging.Logger, *, coords=None,
                     coords_source: str = "default"
                     ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the standardized table and convert x/y/z ONCE into microns.

    Returns ``(df, coordinate_receipt)``. The conversion happens before the
    float32 cast and before a missing z is synthesized, so 2D input stays 2D.
    A parquet stamped by preprocess_xenium.py is already microns and accepts
    only the default declaration (no double scaling).
    """
    from tracer.units import CalibrationError, read_parquet_stamp, to_microns

    log.info("Loading transcripts: %s", path)
    df = pd.read_parquet(path)
    required = {"x", "y", "feature_name", "cell_id"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(
            f"Transcripts parquet missing required columns {missing}. "
            f"Use scripts/preprocess_xenium.py to standardize first. "
            f"Present columns: {sorted(df.columns)}"
        )
    try:
        df, coord_receipt = to_microns(
            df, coords, source=coords_source,
            input_stamp=read_parquet_stamp(path), stamped_by="run_tracer.py")
    except CalibrationError as e:
        raise SystemExit(f"Coordinate calibration: {e}") from None
    log.info("Coordinates: input xy=%s z=%s; calibration source=%s; "
             "applied xy=%s, z=%s",
             coord_receipt["input_units"]["xy"], coord_receipt["input_units"]["z"],
             coord_receipt["calibration_source"],
             coord_receipt["applied"]["xy"].get("formula", coord_receipt["applied"]["xy"]["op"]),
             coord_receipt["applied"]["z"].get("formula", coord_receipt["applied"]["z"]["op"]))
    if "z" not in df.columns:
        df["z"] = np.float32(0.0)
    if "overlaps_nucleus" not in df.columns:
        df["overlaps_nucleus"] = np.uint8(0)
    if "transcript_id" not in df.columns:
        df["transcript_id"] = np.arange(len(df), dtype=np.int64)
    df["cell_id"] = df["cell_id"].astype(str)
    for c in ("x", "y", "z"):
        df[c] = df[c].astype(np.float32)
    df["feature_name"] = df["feature_name"].astype(str)
    df["overlaps_nucleus"] = df["overlaps_nucleus"].astype(np.uint8)
    n_assigned = int((df["cell_id"] != "-1").sum())
    log.info("Loaded: %d rows, %d genes, assigned=%d, unassigned=%d",
             len(df), df["feature_name"].nunique(),
             n_assigned, len(df) - n_assigned)
    return df, coord_receipt


def load_npmi_panel(path: Path, log: logging.Logger) -> pd.DataFrame:
    log.info("Loading NPMI panel: %s", path)
    df = pd.read_csv(path)
    if not {"gene_i", "gene_j"}.issubset(df.columns):
        raise SystemExit(
            f"NPMI panel missing gene_i/gene_j; columns: {list(df.columns)}"
        )
    # Feed ONE row per undirected pair. The pipeline symmetrizes W itself
    # (build_sparse_pmi_matrix_from_long folds edges into the upper triangle
    # and _symmetric_csr_arrays mirrors them). Emitting (j, i) here as well
    # would be *summed* by the COO->CSR builder and DOUBLE every PMI value —
    # halving every calibrated threshold. Collapse on the undirected key so a
    # one-directional OR an already-symmetric panel both yield single values.
    ui = np.minimum(df["gene_i"].astype(str), df["gene_j"].astype(str))
    uj = np.maximum(df["gene_i"].astype(str), df["gene_j"].astype(str))
    df = df.assign(_ukey=ui + "\x00" + uj)
    n_before = len(df)
    df = df.loc[ui != uj].drop_duplicates("_ukey", keep="first")
    panel = df.drop(columns="_ukey").reset_index(drop=True)
    if len(panel) != n_before:
        log.info("NPMI panel: collapsed %d -> %d one-directional pairs "
                 "(self/duplicate/reverse rows dropped)", n_before, len(panel))
    log.info("NPMI panel: %d one-directional rows; PMI: %s, NPMI: %s",
             len(panel),
             "yes" if "PMI" in panel.columns else "no",
             "yes" if "NPMI" in panel.columns else "no")
    return panel


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_tracer(df: pd.DataFrame, panel: pd.DataFrame, *,
               platform_name: str, user_config: Path | None,
               pmi_threshold_override: float | None,
               g_z_um_override: float | str | None,
               log: logging.Logger,
               coordinates=None,
               diagnostics: dict | None = None):
    """Apply config + invoke the canonical SEG pipeline.

    ``coordinates`` is the resolved [coordinates] declaration (CLI over
    config) that load_transcripts applied; it is stored on cfg so the
    receipt shows it. ``diagnostics`` collects the resolved z-bin.
    """
    import dataclasses
    from tracer.config import load_config
    import tracer.pipeline as pipeline

    # Layering inside load_config: default < platform preset < user config.
    cfg = load_config(path=user_config, platform=platform_name)
    if coordinates is not None:
        cfg = dataclasses.replace(cfg, coordinates=coordinates)
    if g_z_um_override is not None:
        # Highest-precedence layer: explicit CLI override of stitch.g_z_um
        # (explicit CLI > user config > platform preset > default). The
        # pipeline resolves "auto" against the observed z at run time.
        cfg = dataclasses.replace(
            cfg, stitch=dataclasses.replace(cfg.stitch, g_z_um=g_z_um_override)
        )
        log.info("g_z_um override (CLI): stitch.g_z_um = %r", g_z_um_override)
    else:
        log.info("g_z_um from %s: stitch.g_z_um = %r",
                 "user config/platform preset/default", cfg.stitch.g_z_um)
    if pmi_threshold_override is not None:
        # PMI threshold lives at the module level (`pipeline.PMI_THR`) for
        # legacy reasons; mirror it onto the config so the receipt reflects
        # the override.
        pipeline.PMI_THR = float(pmi_threshold_override)
        # The Group cascade reads its threshold from cfg.group.
        cfg = dataclasses.replace(
            cfg,
            phase1=dataclasses.replace(
                cfg.phase1, pmi_threshold=float(pmi_threshold_override)),
            group=dataclasses.replace(
                cfg.group, cascade_pmi_threshold=float(pmi_threshold_override)),
        )
        log.info("PMI threshold override: pipeline.PMI_THR = %.4f",
                 pipeline.PMI_THR)
    log.info("Calling run_segmented_pipeline (df=%d rows, panel=%d pairs)",
             len(df), len(panel))
    os.environ.setdefault("TRACER_STAGE_VERBOSE", "1")
    df_out, progression = pipeline.run_segmented_pipeline(
        df=df, npmi_panel=panel, cfg=cfg, diagnostics=diagnostics,
    )
    if diagnostics is not None and "z_binning" in diagnostics:
        log.info("Stitch z-bin: g_z_um=%s (%s)",
                 diagnostics["z_binning"]["resolved_g_z_um"],
                 diagnostics["z_binning"]["mode"])
    log.info("TRACER done — %d final stages; output rows=%d",
             len(progression), len(df_out))
    return df_out, progression, cfg


# ---------------------------------------------------------------------------
# Per-cell scores + cell-by-gene
# ---------------------------------------------------------------------------
UNASSIGNED_TOKENS = frozenset({
    "UNASSIGNED", "Unassigned", "unassigned",
    "DROP", "nan", "None", "", "0", "-1", "NA",
})


def build_outputs(
    df_post: pd.DataFrame, *,
    npmi_panel: pd.DataFrame, log: logging.Logger,
    label_col: str = "tracer_id", min_tx: int = 5, tau: float | None = None,
    score_mode: str = "count",
) -> tuple[pd.DataFrame, "anndata.AnnData"]:
    """Compute per-cell purity/conflict + build cell-by-gene AnnData.

    ``score_mode`` selects the per-cell scoring:
      - ``"count"`` (default): coherence = fraction of gene pairs above/below
        ±tau; bounded, PMI-safe, and identical to the segmentation's
        ``stitching.coherence(mode="count")``.
      - ``"magnitude"``: the ReLU strength-weighted scores. On PMI its absolute
        purity is unbounded and its relative form is single-pair-driven in
        sparse cells (~⅓ of the signal from one pair at ~6 genes); it agrees
        with count ~94% elsewhere. Opt in deliberately.

    ``tau`` is the coherence threshold / ReLU dead-zone (a pair counts when
    ``w > tau`` / ``w < -tau``). When ``None`` it tracks the panel metric scale:
    a PMI panel uses 0.2 (the PMI enrichment cutoff, = pipeline ``PMI_THR``); a
    bounded NPMI panel uses 0.05.
    """
    import anndata as ad
    import scipy.sparse as sp
    from tracer.metrics import (
        build_cell_gene_matrix, build_pmi_matrix, compute_cell_coherence,
    )

    # Metric-conditional dead-zone: track the metric scale of the panel the
    # scoring matrix is built on. PMI panels use the PMI enrichment cutoff
    # (0.2, = pipeline PMI_THR); bounded NPMI panels keep the ±1-scale 0.05.
    if tau is None:
        _mcol = "PMI" if "PMI" in npmi_panel.columns else "NPMI"
        tau = 0.2 if _mcol == "PMI" else 0.05
        log.info("Coherence threshold=%.3f (auto, %s-scale panel)", tau, _mcol)

    # Auto-detect the assignment column: prefer the reconciled `tracer_id`, then
    # legacy `stitched`/`cell_id` (older outputs or synthetic frames) so scoring
    # works across output formats instead of KeyError-ing on a fixed default.
    if label_col not in df_post.columns:
        label_col = next((c for c in ("tracer_id", "stitched", "cell_id")
                          if c in df_post.columns), label_col)

    if "_etype" in df_post.columns:
        keep_mask = df_post["_etype"].astype(str).isin({"cell", "partial", "component"})
    else:
        keep_mask = ~df_post[label_col].astype(str).isin(UNASSIGNED_TOKENS)
    work = df_post.loc[keep_mask, [label_col, "feature_name", "x", "y", "z"]].copy()
    work = work.rename(columns={label_col: "cell_id"})

    cell_ids, _genes_cell, M, col_idx = build_cell_gene_matrix(
        work, min_transcripts=min_tx, genes_npm=npmi_panel,
        cell_col="cell_id", exclude_ids=set(UNASSIGNED_TOKENS),
    )
    # build_pmi_matrix is metric-agnostic (reads PMI or NPMI, assigns +
    # self-symmetrizes), so the bootstrap PMI panel goes straight in.
    npmi_mat, _gix = build_pmi_matrix(npmi_panel)
    if score_mode == "count":
        # SAME metric the segmentation uses (stitching.coherence(mode="count")):
        # purity/conflict are fractions of gene pairs above/below ±tau,
        # coherence = purity - conflict. Bounded and PMI-safe.
        _, _, _, scores = compute_cell_coherence(
            M=M, col_idx=col_idx, npmi_mat=npmi_mat, threshold=tau, cell_ids=cell_ids,
        )
    elif score_mode == "magnitude":
        # Opt-in strength-weighted ReLU scoring (see docstring caveats).
        from tracer.metrics import compute_cell_purity_relu, compute_cell_conflict_relu
        _, _, _, pur = compute_cell_purity_relu(
            M=M, col_idx=col_idx, npmi_mat=npmi_mat, tau=tau, cell_ids=cell_ids,
        )
        _, _, _, conf = compute_cell_conflict_relu(
            M=M, col_idx=col_idx, npmi_mat=npmi_mat, tau=tau, cell_ids=cell_ids,
        )
        scores = (
            pur.rename(columns={"cell_purity_relu": "purity_score"})
               [["cell_id", "purity_score", "signal_strength",
                 "relative_purity", "relative_conflict"]]
            .merge(conf.rename(columns={"cell_conflict_relu": "conflict_score"})
                       [["cell_id", "conflict_score"]], on="cell_id", how="outer")
        )
        # bounded net-polarity analogue of the count coherence column
        scores["coherence"] = scores["relative_purity"] - scores["relative_conflict"]
        scores = scores[["cell_id", "purity_score", "conflict_score", "coherence",
                         "relative_purity", "relative_conflict", "signal_strength"]]
    else:
        raise SystemExit(
            f"--score-mode must be 'count' or 'magnitude', got {score_mode!r}"
        )
    log.info("Per-cell scores (%s): %d with purity, %d total in cell-by-gene",
             score_mode, int(scores["purity_score"].notna().sum()), len(cell_ids))

    # Cell-by-gene AnnData (counts layer + score obs).
    cg = (
        work.groupby(["cell_id", "feature_name"], observed=True).size()
            .rename("count").reset_index()
    )
    cell_cat = pd.Categorical(cg["cell_id"])
    gene_cat = pd.Categorical(cg["feature_name"])
    X = sp.csr_matrix(
        (cg["count"].to_numpy(dtype=np.int32),
         (cell_cat.codes, gene_cat.codes)),
        shape=(len(cell_cat.categories), len(gene_cat.categories)),
    )
    obs = scores.set_index("cell_id").reindex(cell_cat.categories.astype(str))
    var = pd.DataFrame(index=pd.Index(gene_cat.categories.astype(str),
                                       name="feature_name"))
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers["counts"] = X.copy()
    return scores, adata


# ---------------------------------------------------------------------------
# Output dump
# ---------------------------------------------------------------------------
def write_outputs(
    df_post: pd.DataFrame, scores: pd.DataFrame, adata, *,
    outdir: Path, sample_name: str, args, cfg, panel_path: Path,
    transcripts_path: Path, progression: list[dict[str, Any]],
    timer: Timer, log: logging.Logger,
    coordinates: dict[str, Any] | None = None,
    z_binning: dict[str, Any] | None = None,
) -> None:
    outputs = outdir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    df_post.to_parquet(outputs / "transcripts_tracer_refined.parquet",
                       index=False, compression="snappy")
    adata.write_h5ad(outputs / "cell_by_gene_tracer.h5ad")
    scores.to_csv(outputs / "cell_scores.tsv.gz", sep="\t", index=False,
                  compression="gzip")
    log.info("Wrote outputs to %s/outputs/", outdir)

    # config_receipt.json
    from tracer.config import to_dict as cfg_to_dict
    receipt = {
        "command": " ".join(sys.argv),
        "args": {k: str(v) if isinstance(v, Path) else v
                 for k, v in vars(args).items()},
        "sample_name": sample_name,
        "platform_name": args.platform,
        "config": cfg_to_dict(cfg),
        # Input units, calibration + source, the conversion applied, and the
        # Stitch z-bin actually used (cfg.stitch.g_z_um may say "auto").
        "coordinates": coordinates,
        "z_binning": z_binning,
        "inputs": {
            "transcripts": str(transcripts_path),
            "transcripts_sha1": file_sha1(transcripts_path),
            "transcripts_rows": int(len(df_post)),
            "npmi": str(panel_path),
            "npmi_sha1": file_sha1(panel_path),
        },
        "host": {
            "hostname": socket.gethostname(),
            "python": sys.version.split()[0],
            "platform": _platform.platform(),
            "executable": sys.executable,
        },
        "git_commit": git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(outdir / "config_receipt.json", "w") as f:
        json.dump(receipt, f, indent=2, default=str)

    # runtime_memory.json
    rm = {
        "sample_name": sample_name,
        "stages": [asdict(s) for s in timer.stages],
        "total_seconds": float(sum(s.seconds for s in timer.stages)),
        "peak_rss_gb_observed": float(max((s.peak_rss_gb for s in timer.stages), default=0.0)),
    }
    with open(outdir / "runtime_memory.json", "w") as f:
        json.dump(rm, f, indent=2)

    # run_summary.md
    md_lines = [
        f"# TRACER run summary — {sample_name}",
        "",
        f"- Date (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Platform preset: `{args.platform}`",
        f"- Git commit: `{git_commit_hash()}`",
        f"- Seed: {args.seed}",
        f"- PMI threshold override: {args.pmi_threshold}",
        f"- Transcripts: `{transcripts_path}` ({len(df_post):,} final rows)",
        f"- NPMI panel: `{panel_path}`",
    ]
    if coordinates:
        md_lines.append(
            f"- Coordinates: input xy={coordinates['input_units']['xy']}, "
            f"z={coordinates['input_units']['z']}; calibration "
            f"`{coordinates['calibration_source']}`; applied xy "
            f"`{coordinates['applied']['xy'].get('formula', coordinates['applied']['xy']['op'])}`, "
            f"z `{coordinates['applied']['z'].get('formula', coordinates['applied']['z']['op'])}`")
    if z_binning:
        md_lines.append(
            f"- Stitch z-bin: g_z_um = {z_binning['resolved_g_z_um']:g} µm "
            f"(requested {z_binning['requested_g_z_um']!r}; {z_binning['mode']})")
    md_lines += [
        "",
        "## Stage progression",
        "",
        "| Stage | n_cells | n_partials | n_components | n_unassigned_tx | seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in progression:
        md_lines.append(
            f"| {s.get('stage', '')} | "
            f"{s.get('n_cells', 0):,} | {s.get('n_partials', 0):,} | "
            f"{s.get('n_components', 0):,} | {s.get('n_unassigned_tx', 0):,} | "
            f"{(s.get('stage_seconds') or 0):.2f} |"
        )
    md_lines += [
        "",
        "## Top-level outputs",
        "",
        "- `outputs/transcripts_tracer_refined.parquet`",
        "- `outputs/cell_by_gene_tracer.h5ad`",
        "- `outputs/cell_scores.tsv.gz`",
        "",
        "## Runtime",
        "",
        f"- Total wall time: {rm['total_seconds']:.1f} s",
        f"- Peak RSS observed: {rm['peak_rss_gb_observed']:.2f} GB",
    ]
    with open(outdir / "run_summary.md", "w") as f:
        f.write("\n".join(md_lines) + "\n")
    log.info("Wrote run_summary.md, config_receipt.json, runtime_memory.json")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> int:
    args = build_argparser().parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if any(args.outdir.iterdir()) and not args.overwrite:
        # Allow re-runs: only block when the canonical outputs already exist.
        sentinel = args.outdir / "outputs" / "transcripts_tracer_refined.parquet"
        if sentinel.exists():
            raise SystemExit(
                f"outdir {args.outdir} already contains a TRACER run "
                f"({sentinel}). Pass --overwrite to replace it."
            )

    log = setup_logging(args.outdir)
    log.info("=== run_tracer.py ===")
    log.info("Sample: %s; platform: %s; seed: %d",
             args.sample_name, args.platform, args.seed)

    np.random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    timer = Timer(log)

    # Coordinate units: [coordinates] from defaults < platform < user config,
    # then the CLI flags. Applied once, at load.
    from tracer.config import load_config
    from tracer.units import CalibrationError, coordinates_from_args
    try:
        coords, coords_source = coordinates_from_args(
            args, load_config(path=args.user_config,
                              platform=args.platform).coordinates)
    except (CalibrationError, ValueError) as e:
        raise SystemExit(f"Coordinate calibration: {e}") from None
    diagnostics: dict[str, Any] = {}

    with timer.time("load_transcripts"):
        df, coord_receipt = load_transcripts(
            args.transcripts, log, coords=coords, coords_source=coords_source)
    with timer.time("load_npmi"):
        panel = load_npmi_panel(args.npmi, log)
    with timer.time("run_pipeline"):
        df_post, progression, cfg = run_tracer(
            df, panel,
            platform_name=args.platform,
            user_config=args.user_config,
            pmi_threshold_override=args.pmi_threshold,
            g_z_um_override=args.g_z_um,
            log=log,
            coordinates=coords,
            diagnostics=diagnostics,
        )
    with timer.time("build_outputs"):
        scores, adata = build_outputs(
            df_post, npmi_panel=panel, log=log,
            label_col="tracer_id",
            min_tx=args.min_tx_per_cell_for_scores, tau=args.tau,
            score_mode=args.score_mode,
        )
    with timer.time("write_outputs"):
        write_outputs(
            df_post, scores, adata,
            outdir=args.outdir, sample_name=args.sample_name,
            args=args, cfg=cfg,
            panel_path=args.npmi, transcripts_path=args.transcripts,
            progression=progression, timer=timer, log=log,
            coordinates=coord_receipt,
            z_binning=diagnostics.get("z_binning"),
        )

    log.info("DONE. Total wall: %.1fs",
             sum(s.seconds for s in timer.stages))
    return 0


if __name__ == "__main__":
    sys.exit(main())
