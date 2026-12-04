"""Simulate 2D Rayleigh–Bénard trajectories and export the training arrays."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np


DATA_DIR = Path(__file__).resolve().parent / "data/rb"
NX, NZ = 128, 64
DT = 0.01
TRAIN_SEEDS = [*range(0, 291, 10), *range(410, 601, 10)]
TEST_SEEDS = [390, 400, *range(610, 781, 10)]
CHANNELS = ("b", "u_x", "u_z", "p")


def build_solver():
    import dedalus.public as d3

    Lx, Lz = 3, 1
    Ra, Pr = 5e4, 1
    kappa, nu = (Ra * Pr) ** -0.5, (Ra / Pr) ** -0.5
    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64)
    xb = d3.RealFourier(coords["x"], size=NX, bounds=(0, Lx), dealias=1.5)
    zb = d3.ChebyshevT(coords["z"], size=NZ, bounds=(0, Lz), dealias=1.5)
    ex, ez = coords.unit_vector_fields(dist)
    p = dist.Field(name="p", bases=(xb, zb))
    b = dist.Field(name="b", bases=(xb, zb))
    u = dist.VectorField(coords, name="u", bases=(xb, zb))
    tau_p = dist.Field(name="tau_p")
    tau_b1, tau_b2 = (dist.Field(name=f"tau_b{i}", bases=xb) for i in (1, 2))
    tau_u1, tau_u2 = (dist.VectorField(coords, name=f"tau_u{i}", bases=xb) for i in (1, 2))
    lift_basis = zb.derivative_basis(1)

    def lift(a):
        return d3.Lift(a, lift_basis, -1)

    grad_u = d3.grad(u) + ez * lift(tau_u1)
    grad_b = d3.grad(b) + ez * lift(tau_b1)
    problem = d3.IVP([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2], namespace=locals())
    problem.add_equation("trace(grad_u) + tau_p = 0")
    problem.add_equation("dt(b) - kappa*div(grad_b) + lift(tau_b2) = -u@grad(b)")
    problem.add_equation("dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift(tau_u2) = -u@grad(u)")
    problem.add_equation("b(z=0) = Lz")
    problem.add_equation("u(z=0) = 0")
    problem.add_equation("b(z=Lz) = 0")
    problem.add_equation("u(z=Lz) = 0")
    problem.add_equation("integ(p) = 0")

    return problem.build_solver(d3.RK222), b, u, p, ex, ez


def simulate(seed, base, steps):
    from mpi4py import MPI

    solver, b, u, p, ex, ez = build_solver()
    dist = b.dist
    if dist.comm.bcast(base.exists() if dist.comm.rank == 0 else None):
        raise FileExistsError(base)
    b.fill_random("g", seed=seed, distribution="uniform", low=-0.1, high=0.1)
    u["g"] = 0
    handler = solver.evaluator.add_file_handler(str(base), sim_dt=DT, max_writes=steps + 2, parallel="gather")
    for name, field in (("b", b), ("p", p), ("u_x", u @ ex), ("u_z", u @ ez)):
        handler.add_task(field, name=name)
    # Dedalus records the start of each step, including t=0.
    for _ in range(steps + 1):
        solver.step(DT)
        finite = np.isfinite(b["g"]).all() and np.isfinite(u["g"]).all()
        if not dist.comm.allreduce(bool(finite), op=MPI.LAND):
            raise FloatingPointError(f"Non-finite state at seed {seed}, iteration {solver.iteration}")


def export(raw_dir, output_dir, train, test, steps):
    names = ("train_data", "test_data", "time", "x", "z")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (output_dir / f"{name}.npy").exists():
            raise FileExistsError(output_dir / f"{name}.npy")
    shape = (steps + 1, NX, NZ)
    reference = None
    with TemporaryDirectory(dir=output_dir) as tmp:
        stage = Path(tmp)
        for split, seeds in (("train_data", train), ("test_data", test)):
            data = np.lib.format.open_memmap(stage / f"{split}.npy", mode="w+", dtype=np.float64,
                                             shape=(len(seeds), *shape, len(CHANNELS)))
            for row, seed in enumerate(seeds):
                filename = f"seed{seed}_s1.h5"
                path = raw_dir / f"seed{seed}" / filename
                if not path.exists():
                    path = raw_dir / filename
                with h5py.File(path, "r") as h5:
                    fields = [h5[f"tasks/{name}"] for name in CHANNELS]
                    if any(f.shape != shape for f in fields):
                        raise ValueError(f"{path}: expected {shape} for each field")
                    b = fields[0]
                    axes = (h5["scales/sim_time"][:], b.dims[1][0][:], b.dims[2][0][:])
                    if reference is None:
                        np.testing.assert_allclose(axes[0], np.arange(steps + 1) * DT, rtol=0, atol=1e-9)
                        reference = axes
                        for name, axis in zip(("time", "x", "z"), axes):
                            np.save(stage / f"{name}.npy", axis)
                    else:
                        for axis, ref in zip(axes, reference):
                            np.testing.assert_allclose(axis, ref, rtol=0, atol=1e-9, err_msg=str(path))
                    for i in range(0, steps + 1, 32):
                        frames = slice(i, i + 32)
                        block = np.stack([f[frames] for f in fields], axis=-1)
                        if not np.isfinite(block).all():
                            raise ValueError(f"{path}: non-finite values in frames {frames}")
                        data[row, frames] = block
            del data
        for name in names:
            (output_dir / f"{name}.npy").hardlink_to(stage / f"{name}.npy")
    print(f"Saved {len(train)} training and {len(test)} test trajectories to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    sim = modes.add_parser("simulate", help="Run the Dedalus forward solver.")
    sim.add_argument("--seeds", type=int, nargs="+", default=sorted(TRAIN_SEEDS + TEST_SEEDS))
    pack = modes.add_parser("export", help="Convert the HDF5 trajectories to NumPy.")
    pack.add_argument("--train-seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    pack.add_argument("--test-seeds", type=int, nargs="+", default=TEST_SEEDS)
    pack.add_argument("--output-dir", type=Path, default=DATA_DIR)
    for cmd in (sim, pack):
        cmd.add_argument("--raw-dir", type=Path, default=DATA_DIR / "forward_states")
        cmd.add_argument("--steps", type=int, default=3500)
    args = parser.parse_args()
    seeds = args.seeds if args.mode == "simulate" else args.train_seeds + args.test_seeds
    if len(set(seeds)) != len(seeds) or min(seeds) < 0 or args.steps < 1:
        parser.error("Use distinct nonnegative seeds and a positive step count.")
    if args.mode == "simulate":
        args.raw_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            simulate(seed, args.raw_dir / f"seed{seed}", args.steps)
    else:
        export(args.raw_dir, args.output_dir, args.train_seeds, args.test_seeds, args.steps)


if __name__ == "__main__":
    main()
