"""Check Junior full-body training and serving against the same physical sample (CPU)."""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from hydra import compose, initialize_config_dir
from safetensors import safe_open

from openwam.dataloader.junior import FULL_BODY_MAP
from openwam.dataloader.registry import build_dataset
from openwam.dataloader.utils.unify_action import parse_unify_spec
from openwam.deploy.model_loader import _build_normalizer
from openwam.model.architectures.base import BaseWAMArchitecture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--weights", type=Path, help="Optional Alpha safetensors; test action decoder gradients")
    args = parser.parse_args()
    data = args.dataset.resolve()
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="train", overrides=["dataloader=junior_fullbody"])
    config.dataloader.dataset_dir = str(data)
    reader = build_dataset(config.dataloader)
    sample = reader[0]
    norm = _build_normalizer(config, str(data / "meta"))
    meta = reader._eps_df.iloc[0]
    first_file = data / f"data/chunk-{int(meta['data/chunk_index']):03d}/file-{int(meta['data/file_index']):03d}.parquet"
    table = pq.read_table(first_file, columns=["observation.state", "action", "episode_index"])
    row = int(np.flatnonzero(table["episode_index"].to_numpy() == meta.episode_index)[0])
    state = np.asarray(table["observation.state"][row].as_py(), dtype=np.float32)
    action = np.asarray(table["action"][row].as_py(), dtype=np.float32)
    slots = parse_unify_spec(FULL_BODY_MAP)
    np.testing.assert_array_equal(np.flatnonzero(sample["action_mask"][0]), slots)
    np.testing.assert_array_equal(np.flatnonzero(sample["proprio_mask"].reshape(-1)), slots)
    np.testing.assert_allclose(norm.normalize(state), sample["proprio"][0].numpy(), atol=2e-6)
    np.testing.assert_allclose(norm.unnormalize(sample["action"][0].numpy()), action, atol=2e-6)
    print(f"{len(reader)} windows; action {tuple(sample['action'].shape)}, proprio {tuple(sample['proprio'].shape)}")
    print(f"{len(slots)} supervised slots; train/serve normalization and physical output match")
    if args.weights:
        with safe_open(args.weights, framework="pt", device="cpu") as ckpt:
            weight = ckpt.get_tensor("action_backbone.action_decoder.weight").float().requires_grad_()
            encoder_shape = ckpt.get_slice("action_backbone.action_encoder.weight").get_shape()
        assert encoder_shape == [weight.shape[1], weight.shape[0]] and weight.shape[0] == 80
        generator = torch.Generator().manual_seed(0)
        hidden = torch.randn(1, len(sample["action"]), weight.shape[1], generator=generator)
        prediction = torch.nn.functional.linear(hidden, weight)
        pad = ~sample["action_mask"].unsqueeze(0)

        class UnitWeight:
            def training_weight(self, steps):
                return torch.ones_like(steps, dtype=torch.float32)

        loss = BaseWAMArchitecture._compute_action_loss(
            None, prediction, sample["action"].unsqueeze(0), torch.tensor([0]),
            UnitWeight(), {"action_is_pad": pad}, torch.device("cpu"))
        loss.backward()
        np.testing.assert_array_equal(torch.where(weight.grad.abs().sum(dim=1) > 0)[0].numpy(), slots)
        print("Foundation decoder and real loss: all 42 supervised output rows receive gradients")


if __name__ == "__main__":
    main()
