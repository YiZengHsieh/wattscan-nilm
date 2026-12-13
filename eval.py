"""Evaluate WattScan: per-appliance state F1 and power MAE."""
import argparse

import torch

from model import WattScan
from train import synthetic_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint from train.py (optional)")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--appliances", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WattScan(dim=args.dim, num_appliances=args.appliances).to(device).eval()
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
    feats, state, power = synthetic_batch(4, 256, args.appliances, device)
    with torch.no_grad():
        out = model(feats)
    pred_state = (torch.sigmoid(out["state_logits"]) > 0.5).float()
    tp = (pred_state * state).sum(dim=(0, 1))
    fp = (pred_state * (1 - state)).sum(dim=(0, 1))
    fn = ((1 - pred_state) * state).sum(dim=(0, 1))
    f1 = (2 * tp / (2 * tp + fp + fn + 1e-6)).mean().item()
    mae = (out["power"] - power).abs().mean().item()
    print(f"state F1={f1:.4f} power MAE={mae:.4f} (synthetic batch)")
    print("note: synthetic data only checks the pipeline; it is not a benchmark result.")


if __name__ == "__main__":
    main()
