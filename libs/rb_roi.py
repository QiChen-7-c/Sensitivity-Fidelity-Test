"""Centered grid region for the RB terminal objective."""


def add_roi_args(parser):
    parser.add_argument("--roi", choices=("center",), default="center")
    parser.add_argument("--roi-size", type=int, default=8)


def center_bounds(nx, nz, size):
    if not 1 <= size <= min(nx, nz):
        raise ValueError(f"ROI size {size} is invalid on a {nx} × {nz} grid.")
    x, z = (nx - size) // 2, (nz - size) // 2
    return x, x + size, z, z + size
