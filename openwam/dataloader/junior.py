"""Reader for Junior teleop demonstrations converted to LeRobot v3.

Produced by ``scripts/junior/convert_junior_raw_to_lerobot.py`` from
``junior_openwam_collect`` raw episodes. One bucket = one converted dataset
directory (single-bucket mode only).

Raw 30-D layout shared by ``observation.state`` and ``action``::

    0:3 left link7 xyz | 3:9 left rot6d | 9:15 left hand (6)
    15:18 right xyz    | 18:24 right rot6d | 24:30 right hand (6)

with ``unify_action_map: ["0-8", "10-15", "34-42", "44-49"]`` placing it into
OpenWAM-alpha's 80-D slots (gripper slots 9/43 stay masked). Action and state
use separate min-max statistics (``junior_eef`` / ``junior_eef_state`` in
``meta/normalization_stats.npy``) with rot6d pinned to identity; the same file
is copied into checkpoints for deployment.
"""

from __future__ import annotations

from typing import ClassVar, Tuple

import numpy as np

from openwam.dataloader.bases import LeRobotV3Reader
from openwam.dataloader.utils.lerobotv3 import DataContractError
from openwam.dataloader.utils.normalization import apply_normalization, materialize_eef_stats, pin_rot6d_identity

JUNIOR_DIM = 30
JUNIOR_ROT6D_DIMS = (3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23)
JUNIOR_ACTION_MODE = "junior_eef"
JUNIOR_CAMERA = "observation.images.cam_head"


class JuniorDataset(LeRobotV3Reader):
    DATASET_NAME: ClassVar[str] = "Junior"
    NEEDED_COLS: ClassVar[Tuple[str, ...]] = ("task_index", "observation.state", "action")
    HEAD_CAMERA: ClassVar[str] = JUNIOR_CAMERA
    ACTION_DIM: ClassVar[int] = JUNIOR_DIM
    DEPLOY_ACTION_MODE: ClassVar[str] = JUNIOR_ACTION_MODE
    DEFAULT_NORMALIZE_MODE: ClassVar[str] = "min-max"
    PROMPT_FILE_REQUIRED: ClassVar[bool] = True

    def _post_init(self, info: dict) -> None:
        features = info.get("features", {})
        for key in ("observation.state", "action"):
            shape = list(features.get(key, {}).get("shape", []))
            if shape != [self._raw_action_dim]:
                raise DataContractError(f"Junior({self._dataset_id}): feature {key!r} must have shape "
                                        f"[{self._raw_action_dim}], got {shape}")

    def _load_stats(self, info: dict):
        self._state_stats = None
        if not self._normalize_mode or self._normalize_mode in ("none", "null"):
            return None
        path = self._dataset_dir / "meta" / "normalization_stats.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Junior({self._dataset_id}): {path} missing; rerun the converter")
        raw = np.load(path, allow_pickle=True).item()
        mode = self.DEPLOY_ACTION_MODE
        missing = [k for k in (mode, f"{mode}_state") if k not in raw]
        if missing:
            raise DataContractError(f"Junior({self._dataset_id}): {path} lacks stats blocks {missing}")

        def materialize(block: str) -> dict:
            stats = materialize_eef_stats(dict(raw[block]), self._normalize_mode, dim=self._raw_action_dim,
                                          strict_minmax=True, source_hint=f"{path}:{block}")
            pin_rot6d_identity(stats, JUNIOR_ROT6D_DIMS)
            return stats

        action_stats = materialize(mode)
        self._state_stats = materialize(f"{mode}_state")
        # The converter wrote both blocks already; checkpointing copies this file.
        self.normalization_stats_path = str(path)
        return action_stats

    def _action_20d(self, win):
        action = np.stack(win["action"].values).astype(np.float32)
        return apply_normalization(action, self._normalization_stats, self._normalize_mode).astype(np.float32)

    def _proprio_20d(self, win):
        state = np.stack(win["observation.state"].values[:1]).astype(np.float32)
        return apply_normalization(state, self._state_stats, self._normalize_mode).astype(np.float32)


# The 30 legacy channels keep their raw order and pretrained slots.
ELBOW_LINKS = ("left_arm_link4", "right_arm_link4")
TORSO_JOINTS = ("joint_motor", "joint_qugan")
WHEEL_JOINTS = tuple(f"joint_wheel{i}" for i in range(1, 5))
BODY_NAMES = [f"{side}_elbow_{axis}" for side in ("left", "right") for axis in "xyz"] + list(TORSO_JOINTS)
BODY_STATE_NAMES = BODY_NAMES + [f"{j}_position" for j in WHEEL_JOINTS]
BODY_ACTION_NAMES = BODY_NAMES + [f"{j}_delta" for j in WHEEL_JOINTS]
FULL_BODY_MAP = ["0-8", "10-15", "34-42", "44-49", "68-79"]


class JuniorFullBodyDataset(JuniorDataset):
    DATASET_NAME = "JuniorFullBody"
    ACTION_DIM = JUNIOR_DIM + len(BODY_ACTION_NAMES)
    DEPLOY_ACTION_MODE = "junior_fullbody"

    def _post_init(self, info: dict) -> None:
        super()._post_init(info)
        for column, suffix in (("observation.state", BODY_STATE_NAMES), ("action", BODY_ACTION_NAMES)):
            if info["features"][column].get("names", [])[JUNIOR_DIM:] != suffix:
                raise DataContractError(f"{column} does not have the Junior full-body layout")
        if self._unify:
            from openwam.dataloader.utils.unify_action import parse_unify_spec

            expected = parse_unify_spec(FULL_BODY_MAP)
            if not all(np.array_equal(idx, expected) for idx in (self._unify_dst_index, self._unify_state_dst_index)):
                raise DataContractError("JuniorFullBody requires the canonical 42-to-80 slot map")


__all__ = ["JuniorDataset", "JuniorFullBodyDataset", "JUNIOR_ACTION_MODE", "JUNIOR_DIM", "JUNIOR_ROT6D_DIMS"]
