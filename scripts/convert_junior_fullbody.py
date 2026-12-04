"""Extend a Junior LeRobot v3 dataset with measured elbow, torso and wheel labels."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from openwam.dataloader.junior import (
    BODY_ACTION_NAMES,
    BODY_STATE_NAMES,
    ELBOW_LINKS,
    FULL_BODY_MAP,
    JUNIOR_ROT6D_DIMS,
    TORSO_JOINTS,
    WHEEL_JOINTS,
    JuniorFullBodyDataset,
)


def joint_trace(path, required):
    """Read measured joints in canonical name order, respecting per-row ordering."""
    with h5py.File(path, "r") as f:
        n = int(f.attrs["sample_count"])
        counts = f["state/joint_count"][:n]
        names = f["state/joint_names"][:n]
        position = f["state/position"][:n]
        times = f["source_stamp/state"][:n].astype(np.float64)
        valid = f["valid/state"][:n].astype(bool) & np.isfinite(times) & (times > 0)
    indices = {}
    trace = np.full((n, len(required)), np.nan)
    for i in np.flatnonzero(valid):
        row = tuple(names[i, :counts[i]])
        if row not in indices:
            lookup = {name.decode(): j for j, name in enumerate(row)}
            indices[row] = [lookup[name] for name in required] if set(required) <= lookup.keys() else None
        if indices[row] is not None:
            trace[i] = position[i, indices[row]]
    rows = np.flatnonzero(valid & np.isfinite(trace).all(axis=1))
    rows = rows[np.argsort(times[rows], kind="stable")]
    if rows.size:
        rows = rows[np.r_[True, np.diff(times[rows]) > 1e-6]]
    if rows.size < 2:
        raise ValueError(f"{path}: insufficient valid joint feedback for full-body labels")
    trace = trace[rows]
    for wheel in WHEEL_JOINTS:
        col = required.index(wheel)
        trace[:, col] = np.unwrap(trace[:, col])
    return times[rows], trace


def resample(times, trace, targets, max_gap, path):
    if targets.min() < times[0] - 1e-7 or targets.max() > times[-1] + 1e-7:
        raise ValueError(f"{path}: missing measured feedback at a label timestamp")
    hi = np.searchsorted(times, targets).clip(1, len(times) - 1)
    exact = np.minimum(abs(targets - times[hi]), abs(targets - times[hi - 1])) < 1e-7
    if np.any((times[hi] - times[hi - 1] > max_gap + 1e-7) & ~exact):
        raise ValueError(f"{path}: interpolation would cross a gap larger than {max_gap}s")
    return np.stack([np.interp(targets, times, col) for col in trace.T], axis=1)


def extend(args, legacy, src, out):
    meta = src / "meta"
    info = json.loads((meta / "info.json").read_text())
    report = json.loads((meta / "junior_conversion.json").read_text())
    if report["action_mode"] != "junior_eef" or report["action_source"] != "measured state at t + 1/fps":
        raise ValueError("Expected a 30-D Junior dataset with next-measured-state actions")
    if hashlib.sha256(args.urdf.read_bytes()).hexdigest() != report["urdf_sha256"]:
        raise ValueError("URDF differs from the one used for the original wrist labels")
    for key in ("observation.state", "action"):
        if info["features"][key]["names"] != legacy.FEATURE_NAMES:
            raise ValueError(f"{key}: unexpected original field order")
    fps = float(info["fps"])
    episode_meta = pd.read_parquet(meta / "episodes").set_index("episode_index")
    if not episode_meta.index.is_unique:
        raise ValueError("Duplicate episode indices in source metadata")
    train_start, train_end = map(int, info["splits"]["train"].split(":"))
    wrists = {s: legacy.UrdfChain(args.urdf, "base_link", link) for s, link in legacy.EE_FRAMES.items()}
    elbows = [legacy.UrdfChain(args.urdf, "base_link", link) for link in ELBOW_LINKS]
    required = sorted(set(TORSO_JOINTS + WHEEL_JOINTS).union(
        *(chain.moving for chain in [*elbows, *wrists.values()]), *legacy.HAND_JOINTS.values()))
    read = lru_cache(maxsize=1)(lambda path: joint_trace(path, required))
    columns = {"observation.state": BODY_STATE_NAMES, "action": BODY_ACTION_NAMES}
    train_values = {key: [] for key in columns}
    count = 0
    for file in sorted((src / "data").rglob("*.parquet")):
        table = pq.read_table(file)
        ids = table["episode_index"].to_numpy()
        stamps = table["raw.stamp"].to_numpy()
        vectors = {k: np.stack(table[k].to_pylist()).astype(np.float32) for k in columns}
        extra = {k: np.empty((len(ids), len(names)), np.float32) for k, names in columns.items()}
        for ep in np.unique(ids):
            at = np.flatnonzero(ids == ep)
            path = Path(episode_meta.loc[ep, "meta/source_file"])
            times, trace = read(path)
            targets = np.r_[stamps[at], stamps[at] + 1.0 / fps]
            q = dict(zip(required, resample(times, trace, targets, report["args"]["max_state_gap"], path).T))
            # Check source identity, timestamps, FK convention and the one-frame action shift.
            original = legacy.eef_state(wrists, q)
            size = len(at)
            for key, values in zip(columns, (original[:size], original[size:])):
                if not np.allclose(vectors[key][at], values, rtol=0, atol=2e-5):
                    raise ValueError(f"{path}, episode {ep}: reconstructed {key} disagrees with original")
            body = np.column_stack([*(chain(q)[:, :3, 3] for chain in elbows), *(q[j] for j in TORSO_JOINTS)])
            wheels = np.column_stack([q[j] for j in WHEEL_JOINTS])
            angles = (wheels[:size] + np.pi) % (2 * np.pi) - np.pi
            extra["observation.state"][at] = np.column_stack([body[:size], angles])
            extra["action"][at] = np.column_stack([body[size:], wheels[size:] - wheels[:size]])
        for key in columns:
            expanded = np.column_stack([vectors[key], extra[key]])
            train_values[key].append(expanded[(ids >= train_start) & (ids < train_end)])
            array = pa.FixedSizeListArray.from_arrays(pa.array(expanded.ravel()), expanded.shape[1])
            table = table.set_column(table.schema.get_field_index(key), key, array)
        dest = out / file.relative_to(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dest)
        count += len(table)
    if count != info["total_frames"] or count == 0:
        raise ValueError(f"Expected {info['total_frames']} frames, found {count}")
    shutil.copytree(meta, out / "meta")
    shutil.copytree(src / "videos", out / "videos")
    for key, names in columns.items():
        info["features"][key].update(shape=[JuniorFullBodyDataset.ACTION_DIM], names=legacy.FEATURE_NAMES + names)
    mode = JuniorFullBodyDataset.DEPLOY_ACTION_MODE
    stats = {k: legacy.compute_stats(values) for k, values in train_values.items()}
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    np.save(out / "meta/normalization_stats.npy", {mode: stats["action"], mode + "_state": stats["observation.state"]})
    stats_doc = {
        "action_layout": info["features"]["action"]["names"], "state_layout": info["features"]["observation.state"]["names"],
        "rot6d_dims": list(JUNIOR_ROT6D_DIMS), "computed_on_split": "train",
        **{name: {k: v.tolist() for k, v in stats[col].items()} for col, name in (("action","action"), ("observation.state","state"))},
    }
    (out / "meta/stats_junior.json").write_text(json.dumps(stats_doc, indent=2))
    report.update(converter="scripts/convert_junior_fullbody.py",
                  action_mode=mode, unify_action_map=FULL_BODY_MAP, layout=info["features"]["action"]["names"],
                  state_layout=info["features"]["observation.state"]["names"],
                  action_source="next measured wrists/fingers/elbows/lift/pitch, wheel increments over one step")
    if args.from_h5:
        report["args"]["output"] = str(args.output.resolve())
    else:
        report["source_30d"] = str(src)
    (out / "meta/junior_conversion.json").write_text(json.dumps(report, indent=2))
    print(f"{info['total_episodes']} episodes, {count} frames, {JuniorFullBodyDataset.ACTION_DIM} active channels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing 30-D Junior dataset, or an H5 recording directory/file with --from-h5")
    parser.add_argument("output", type=Path, help="New 42-D LeRobot dataset directory")
    parser.add_argument("--tools-dir", type=Path, default=Path("/data/WAM_Infra/tools/to_openwam"),
                        help="Original Junior FK and conversion utilities")
    parser.add_argument("--urdf", type=Path, help="Defaults to the original converter's Junior URDF")
    parser.add_argument("--from-h5", action="store_true", help="Convert new H5 recordings directly")
    parser.add_argument("--prompt", help="Fallback task instruction for H5 recordings without one")
    args = parser.parse_args()
    if args.prompt is not None and not args.from_h5:
        parser.error("--prompt applies only to --from-h5")
    sys.path.insert(0, str(args.tools_dir.resolve()))
    import convert_collection as legacy
    args.urdf = args.urdf or legacy.DEFAULT_URDF
    dest = args.output.resolve()
    if dest.exists() or dest.is_relative_to(args.source.resolve()):
        parser.error("output must be a new directory outside the source dataset")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".junior-fullbody-") as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        src = args.source.resolve()
        if args.from_h5:
            src = Path(tmp) / "intermediate"
            # The original trimmer looks at arms and fingers only. Keep base-only motion.
            options = [str(args.source), "--output", str(src), "--urdf", str(args.urdf), "--no-trim"]
            if args.prompt is not None:
                options.extend(["--prompt", args.prompt])
            if legacy.main(options):
                raise SystemExit("H5 conversion failed; see the episode diagnostics above")
        extend(args, legacy, src, staged)
        staged.rename(dest)
    print(dest)


if __name__ == "__main__":
    main()
