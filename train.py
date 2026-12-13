"""Train WattScan.

Default mode trains on synthetic aggregate signals (random appliance
on/off schedules summed into one meter trace) so the pipeline can be checked
end to end without any download. For real training, replace
``synthetic_batch`` with aggregate active/reactive power and harmonic
features plus per-appliance labels from your dataset (e.g. UK-DALE, REDD,
AMPds2, UCI household power), keeping the same tensor shapes and
normalizing power to roughly [0, 1].
"""
import argparse

import torch

from model import WattScan, wattscan_loss

APPLIANCE_LEVELS = [0.08, 0.15, 0.30, 0.45, 0.70]  # normalized power levels


def synthetic_batch(batch: int, length: int, num_appliances: int, device):
    state = torch.zeros(batch, length, num_appliances, device=device)
    for a in range(num_appliances):
        # Random switching: each appliance toggles with low probability.
        toggles = (torch.rand(batch, length, device=device) < 0.01).float()
        state[:, :, a] = torch.cumsum(toggles, dim=1) % 2
    levels = torch.tensor(APPLIANCE_LEVELS[:num_appliances], device=device)
    power = state * levels
    aggregate = power.sum(dim=-1, keepdim=True)
    noise = 0.01 * torch.randn(batch, length, 3, device=device)
    feats = torch.cat([aggregate, aggregate * 0.3 + noise[:, :, :1],
                       aggregate * 0.1 + noise[:, :, 1:]], dim=-1)
    return feats, state, power


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--length", type=int, default=256,
                    help="sequence length (multiple of window*coarse_factor^2=256)")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--appliances", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="wattscan.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WattScan(dim=args.dim, num_appliances=args.appliances).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        feats, state, power = synthetic_batch(args.batch, args.length,
                                              args.appliances, device)
        out = model(feats)
        loss, parts = wattscan_loss(out, state, power)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"epoch {epoch}: loss={loss.item():.4f} " +
              " ".join(f"{k}={v:.4f}" for k, v in parts.items()))
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
