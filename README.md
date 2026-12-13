# WattScan

Reference implementation for the manuscript draft:

> **Event-Selective State Space Scanning With Window Attention for Non-Intrusive Load Monitoring in Smart Homes**
> IEEE Transactions on Consumer Electronics (draft, 2026-12-13)

Non-intrusive load monitoring (NILM) from a single aggregate power signal: an event router conditions a causal selective state space scan (steady-state tokens get long memory; switching-event tokens get short memory and exact causal window attention), with cross-scale (second/minute/hour) state exchange and per-appliance state/power heads.

## Status / honesty note

This is a **reference implementation accompanying a manuscript draft**. It
implements the method as described in the paper (router, selective scan,
attention, gate fusion, state exchange, losses) with a random-tensor
forward/backward smoke test (`smoke_test.py`). The experimental numbers in the draft
have **not** been fully validated, and this code does **not** claim to
reproduce the paper's reported results. Train/eval entry points use
synthetic data by default; plug in a real dataset to obtain meaningful
metrics.

## Requirements

- Python 3.10+
- PyTorch 2.0+ (`pip install -r requirements.txt`)

## Quick start

```bash
pip install -r requirements.txt
python smoke_test.py   # CPU forward/backward check, no downloads
python train.py        # synthetic-data training demo
python eval.py         # synthetic-data evaluation demo
```

## Usage

```python
from model import WattScan
import torch

model = WattScan(in_dim=4, dim=64, num_appliances=5)
feats = torch.rand(1, 256, 4)      # aggregate power + harmonic features
out = model(feats)                 # state_logits, power: (1, 256, 5)
```

## Files

- `model.py` — router, selective scan, attention, full network, loss
- `train.py` — training entry point (synthetic data by default)
- `eval.py` — evaluation entry point
- `smoke_test.py` — random-tensor forward/backward check

## License

MIT — see [LICENSE](LICENSE).
