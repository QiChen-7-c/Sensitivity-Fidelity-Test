import argparse
from datetime import date
from pathlib import Path

import numpy as np
import torch

from models.ctefnet import CTEFNet


ROOT = Path(__file__).resolve().parent
MONTHS = [date(y, m, 1) for y in range(1980, 2022) for m in range(1, 13)]
OBS_TIME, PRED_TIME = 12, 24
PREDICTORS = {
    "thetao_5": "pottmp_5", "thetao_wmean": "pottmp_wmean",
    "tauu": "tau_x", "tauv": "tau_y", "uo_5": "ucur_5", "vo_5": "vcur_5",
    "psl": "msl", "mlotst": "dbss_obml", "sos": "salt",
}


def read_godas(root, name):
    with np.load(root / name / f"GODAS_{name}.npz") as archive:
        return archive["data"]


def elnino_events(index):
    if index.ndim != 1 or len(index) < len(MONTHS):
        raise ValueError("Expected a monthly Niño3.4 series covering 1980–2021.")
    warm = index[:len(MONTHS)] > 0.5
    edges = np.flatnonzero(np.diff(warm, prepend=False, append=False))
    for start, stop in edges.reshape(-1, 2):
        if stop - start < 5:
            continue
        event_id = f"elnino_{MONTHS[start]:%Y%m}_{MONTHS[stop - 1]:%Y%m}"
        peak = MONTHS[start + index[start:stop].argmax()]
        novembers = (date(y, 11, 1) for y in range(peak.year - 1, peak.year + 2))
        anchor = min(novembers, key=lambda month: abs(month - peak))
        first = MONTHS.index(anchor)
        if first < OBS_TIME or not 1 <= stop - first <= PRED_TIME:
            raise ValueError(f"{event_id} falls outside the input or forecast window.")
        yield event_id, first, stop


def compute(model, root, device, output):
    events = list(elnino_events(read_godas(root, "nino34")))
    if not events:
        raise ValueError("No El Niño events found.")
    windows = np.array([first for _, first, _ in events])[:, None] + np.arange(-OBS_TIME, 0)
    fields = np.stack([read_godas(root, var)[windows] for var in PREDICTORS.values()], axis=2)
    fields[~np.isfinite(fields) | (np.abs(fields) > 999)] = 0
    inputs = torch.from_numpy(fields.astype(np.float32))

    rows = sum(stop - first for _, first, stop in events)
    gradients = np.empty((rows, *inputs.shape[1:]), dtype=np.float32)
    event_ids, target_months, lead_indices = [], [], []
    for sample, (event_id, first, stop) in zip(inputs, events):
        x = sample.unsqueeze(0).to(device).requires_grad_(True)
        prediction = model(x)
        targets = MONTHS[first:stop]
        for lead, month in enumerate(targets):
            grad, = torch.autograd.grad(prediction[0, 0, lead], x, retain_graph=lead + 1 < len(targets))
            gradients[len(target_months)] = grad[0].cpu().numpy()
            event_ids.append(event_id)
            target_months.append(month.strftime("%Y-%m"))
            lead_indices.append(lead)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, data=gradients, event_ids=event_ids, target_months=target_months,
             lead_indices=lead_indices, predictor_names=list(PREDICTORS))
    print(f"Saved {len(events)} events and {rows} target months to {output}")


def main():
    parser = argparse.ArgumentParser(description="Compute monthly El Niño sensitivity with CTEFNet.")
    parser.add_argument("--godas-dir", type=Path, default=ROOT / "data/enso/GODAS")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/ctefnet/checkpoint.ckpt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/enso/elnino_sensitivity.npz")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = CTEFNet(in_channels=len(PREDICTORS), obs_time=OBS_TIME, pred_time=PRED_TIME)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    compute(model.to(args.device).eval(), args.godas_dir, args.device, args.output)


if __name__ == "__main__":
    main()
