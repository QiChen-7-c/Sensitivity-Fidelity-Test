"""Discrete RK222 adjoint of terminal mean temperature in an RB grid region."""
import argparse
from pathlib import Path

import numpy as np

from generate_rb_data import CHANNELS, DATA_DIR, DT, NX, NZ, build_solver
from libs.rb_roi import add_roi_args, center_bounds


def compute_adjoint(initial, steps, bounds, x, z):
    solver, b, u, p, _, _ = build_solver()
    if not hasattr(solver, "step_adjoint"):
        raise RuntimeError("Install the Dedalus adjoint revision listed in README.md.")
    if b.dist.comm.size != 1:
        raise ValueError("Run the RB adjoint on a single MPI rank.")
    for axis, grid in zip((x, z), b.dist.local_grids(*b.domain.bases)):
        np.testing.assert_allclose(axis, grid.ravel(), atol=1e-7, rtol=0)

    b["g"] = initial[..., 0]
    u["g"] = np.moveaxis(initial[..., 1:3], -1, 0)
    p["g"] = initial[..., 3]
    solver.stop_iteration = steps
    history = []
    for _ in range(steps):
        history.append([field["c"].copy() for field in solver.state])
        solver.step(DT)

    x0, x1, z0, z1 = bounds
    region = np.s_[x0:x1, z0:z1]
    temperature = b["g", 1][region]
    objective = temperature.mean()
    adj = {field: field.get_cotangent() for field in solver.state}
    solver.state_adj = list(adj.values())
    for field in solver.state_adj:
        field["c"] = 0
    adj[b]["g"][region] = 1 / temperature.size

    gradients = {f"grad_{c}": np.empty((steps + 1, NX, NZ)) for c in CHANNELS}
    for k in range(steps, -1, -1):
        gradients["grad_b"][k] = adj[b]["g", 1]
        gradients["grad_u_x"][k], gradients["grad_u_z"][k] = adj[u]["g", 1]
        gradients["grad_p"][k] = adj[p]["g", 1]
        if k:
            for field, coeff in zip(solver.state, history.pop()):
                field["c"] = coeff
            solver.step_adjoint(DT)
    if not np.isfinite(objective) or not all(np.isfinite(g).all() for g in gradients.values()):
        raise FloatingPointError("Non-finite RB objective or adjoint gradient.")
    return objective, gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--trajectory-index", type=int, default=0)
    parser.add_argument("--start-time", type=float, default=10)
    parser.add_argument("--steps", type=int, default=200, help="Number of solver steps of size 0.01.")
    parser.add_argument("--output", type=Path)
    add_roi_args(parser)
    args = parser.parse_args()
    bounds = center_bounds(NX, NZ, args.roi_size)
    data = np.load(args.data_dir / "test_data.npy", mmap_mode="r")
    time, x, z = [np.load(args.data_dir / f"{name}.npy") for name in ("time", "x", "z")]
    if time.ndim != 1 or data.ndim != 5 or data.shape[1:] != (len(time), NX, NZ, len(CHANNELS)):
        parser.error("Expected test_data.npy with axes [trajectory, time, 128, 64, 4] and matching time.npy.")
    if not 0 <= args.trajectory_index < len(data) or args.steps < 1:
        parser.error("Select an existing trajectory and a positive step count.")
    matches = np.flatnonzero(np.isclose(time, args.start_time, atol=1e-8, rtol=0))
    if len(matches) != 1 or matches[0] + args.steps >= len(time):
        parser.error("The selected time window is outside the saved trajectory.")
    start = matches[0]
    times = time[start:start + args.steps + 1]
    np.testing.assert_allclose(times, times[0] + DT * np.arange(len(times)), atol=1e-8, rtol=0)
    x0, x1, z0, z1 = bounds
    output = args.output or (Path(__file__).resolve().parent / "outputs/rb_adjoint" /
                             f"traj{args.trajectory_index}_frame{start}_steps{args.steps}_x{x0}-{x1}_z{z0}-{z1}.npz")
    if output.exists():
        raise FileExistsError(output)
    objective, gradients = compute_adjoint(data[args.trajectory_index, start], args.steps, bounds, x, z)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, objective=objective, times=times, steps=np.arange(len(times)),
                            trajectory_index=args.trajectory_index, roi_indices=bounds,
                            roi_bounds=(x[x0], x[x1 - 1], z[z0], z[z1 - 1]), **gradients)
    print(f"J = {objective:.12g}, x[{x0}:{x1}], z[{z0}:{z1}]. Saved {output}")


if __name__ == "__main__":
    main()
