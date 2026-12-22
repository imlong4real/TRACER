#!/usr/bin/env python3
"""Run TRACER's run_tracer.py unchanged, and also save each transcript's class at every stage.

Usage: run_tracer_with_stages.py --stage-out DIR RUN_TRACER.PY [run_tracer arguments]

The pipeline's ``_record_stage`` hook is wrapped for reading only: nothing is written to the
pipeline's tables, so the partition is the same as without this wrapper. Class codes and the
"neighbouring cell" rule follow the runner behind the manuscript's transcript-fate panels
(TRACER 6cd5768, tutorials/pdac_io/run_pdac_full_sankey.py).
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MAIN, PARTIAL, COMPONENT, UNASSIGNED, DROPPED, NEIGHBOR = range(6)
CLASS_NAMES = ["original cell", "partial", "component", "unassigned", "dropped", "neighboring cell"]
UNASSIGNED_IDS = {"-1", "UNASSIGNED", "nan", "prune_rejected", "group_rejected"}
DROPPED_IDS = {"DROP", "demote_rejected"}
STAGE_KEYS = {
    "input": "input",
    "Prune": "phase1",
    "Phase1-Reassign-1c": "reassign_1c",
    "Split-Phase1": "split_p1",
    "Phase1-Rerank": "rerank",
    "Phase1-QC": "qc_p1",
    "Phase1-Maha-Remerge": "maha_remerge",
    "Split": "split",
    "Rescue": "rescue",
    "Group": "group",
    "Cascade-Split": "cascade_split",
    "Cascade-QC": "cascade_qc",
    "Mid-QC": "mid_qc",
    "Post-Group Rescue": "post_group_rescue",
    "Stitch": "stitch",
    "Demote": "demote",
    "Final Rescue": "final_rescue",
    "Finalize": "finalize",
}


class StageRecorder:
    def __init__(self) -> None:
        self.ids: pd.Index | None = None
        self.classes: dict[str, np.ndarray] = {}

    def snapshot(self, stage: str, df: pd.DataFrame, col: str) -> None:
        key = STAGE_KEYS.get(stage)
        if key is None:
            raise RuntimeError(f"Unknown pipeline stage {stage!r}: update STAGE_KEYS")
        labels, names = pd.factorize(df[col].astype(str))
        names = np.asarray(names, dtype=object)
        if self.ids is None:
            if stage != "input":
                raise RuntimeError("The first recorded stage must be 'input'")
            self.ids = pd.Index(df["transcript_id"].to_numpy())
            if not self.ids.is_unique:
                raise RuntimeError("transcript_id must be unique")
            self.origin, self.origin_names = labels, names
            etype = None
        else:
            etype = df["_etype"].astype(str).to_numpy() if "_etype" in df.columns else None

        name_un = np.array([n in UNASSIGNED_IDS for n in names], dtype=bool)
        name_dr = np.array([n in DROPPED_IDS for n in names], dtype=bool)
        if stage == "input":
            code = np.where(name_un[labels] | name_dr[labels], UNASSIGNED, MAIN).astype(np.int8)
            self.classes[key] = code
            return

        code = np.full(len(df), PARTIAL, dtype=np.int8)
        if etype is not None:
            code[etype == "cell"] = MAIN
            code[etype == "component"] = COMPONENT
        code[name_un[labels]] = UNASSIGNED
        code[name_dr[labels]] = DROPPED

        row = self.ids.get_indexer(df["transcript_id"].to_numpy())
        if (row < 0).any() or len(df) != len(self.ids):
            raise RuntimeError(f"Transcripts changed at stage {stage!r}")
        origin = self.origin[row]
        is_main = code == MAIN
        pair = origin[is_main].astype(np.int64) * len(names) + labels[is_main]
        unique, inverse = np.unique(pair, return_inverse=True)
        moved = np.zeros(len(unique), dtype=bool)
        for i, p in enumerate(unique):
            start = self.origin_names[p // len(names)]
            now = names[p % len(names)]
            moved[i] = (start not in UNASSIGNED_IDS and start not in DROPPED_IDS
                        and now != start and not now.startswith(start + "-"))
        main_code = np.where(moved[inverse], NEIGHBOR, MAIN) if len(unique) else np.zeros(0)
        code[is_main] = main_code.astype(np.int8)

        out = np.empty(len(self.ids), dtype=np.int8)
        out[row] = code
        self.classes[key] = out

    def write(self, outdir: Path) -> None:
        if "finalize" not in self.classes:
            raise RuntimeError("The pipeline finished without recording 'Finalize'")
        outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"transcript_id": self.ids.to_numpy(),
                      **{f"etype_at_{k}": v for k, v in self.classes.items()}}
                     ).to_parquet(outdir / "stage_labels.parquet", index=False)
        pd.DataFrame([{"phase": k, **dict(zip(CLASS_NAMES, np.bincount(v, minlength=6).tolist()))}
                      for k, v in self.classes.items()]).to_csv(outdir / "stage_counts.csv", index=False)


def main() -> None:
    if len(sys.argv) < 4 or sys.argv[1] != "--stage-out":
        raise SystemExit(__doc__)
    stage_out, script = Path(sys.argv[2]), sys.argv[3]

    import tracer.pipeline as pipeline

    recorder, original = StageRecorder(), pipeline._record_stage

    def record(progression, stage_name, df, col):
        recorder.snapshot(stage_name, df, col)
        return original(progression, stage_name, df, col)

    pipeline._record_stage = record
    sys.argv = [script, *sys.argv[4:]]
    sys.path.insert(0, str(Path(script).resolve().parent))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    recorder.write(stage_out)


if __name__ == "__main__":
    main()
