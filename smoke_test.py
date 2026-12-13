"""CPU forward/backward smoke test with random tensors (no downloads)."""
import torch

from model import WattScan, wattscan_loss
from train import synthetic_batch


def main():
    torch.manual_seed(0)
    model = WattScan(in_dim=4, dim=32, num_appliances=5)
    feats, state, power = synthetic_batch(2, 256, 5, "cpu")
    out = model(feats)
    assert out["state_logits"].shape == (2, 256, 5)
    assert out["power"].shape == (2, 256, 5)
    assert out["s"].shape == (2, 256)
    assert (out["power"] >= 0).all()
    loss, parts = wattscan_loss(out, state, power)
    loss.backward()
    print("smoke test passed; loss =", round(loss.item(), 4),
          {k: round(float(v), 4) for k, v in parts.items()})


if __name__ == "__main__":
    main()
