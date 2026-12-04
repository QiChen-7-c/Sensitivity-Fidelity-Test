"""Run the same sensitivity program for one or all four RB models."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

from libs.rb_roi import add_roi_args

ROOT = Path(__file__).resolve().parent
MODELS = ("ifactformer", "fno", "afno", "swin")

parser = argparse.ArgumentParser(description="Unified sensitivity launcher.")
parser.add_argument("--model", choices=(*MODELS, "all"), required=True)
parser.add_argument("--load-dir", type=Path, default=None)
parser.add_argument("--data-dir", type=Path)
parser.add_argument("--checkpoint", default="checkpoint_best.pt")
parser.add_argument("--device", default=None)
add_roi_args(parser)
args = parser.parse_args()
if args.model == "all" and args.load_dir:
    parser.error("--load-dir requires a single model.")
models = MODELS if args.model == "all" else (args.model,)
for name in models:
    load_dir = args.load_dir.resolve() if args.load_dir else ROOT / "checkpoints/rb" / f"{name}_seed1234"
    cmd = [sys.executable, str(ROOT / "sensitivity_rb.py"), "--load-dir", str(load_dir), "--checkpoint", args.checkpoint, "--model-type", name, "--physical-io"]
    cmd += ["--roi", args.roi, "--roi-size", str(args.roi_size)]
    if args.data_dir:
        cmd += ["--data-dir", str(args.data_dir.resolve())]
    if args.device:
        cmd += ["--device", args.device]
    subprocess.run(cmd, check=True, cwd=ROOT)
