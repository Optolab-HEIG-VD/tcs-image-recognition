"""Run image segmentation followed by region visualization."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Detect regions in images, then create annotated previews."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=script_directory / "images",
        help="Source image folder (default: ./images).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_directory / "output",
        help="Folder for region CSV files and masks (default: ./output).",
    )
    parser.add_argument(
        "--visualizations",
        type=Path,
        default=script_directory / "visualizations",
        help="Folder for annotated previews (default: ./visualizations).",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    script_directory = Path(__file__).resolve().parent
    invocation_directory = Path.cwd()
    input_directory = (invocation_directory / args.input).resolve()
    output_directory = (invocation_directory / args.output).resolve()
    visualization_directory = (
        invocation_directory / args.visualizations
    ).resolve()

    commands = (
        (
            "Detecting regions",
            [
                sys.executable,
                str(script_directory / "shape-rec.py"),
                "--input",
                str(input_directory),
                "--output",
                str(output_directory),
            ],
        ),
        (
            "Creating visualizations",
            [
                sys.executable,
                str(script_directory / "visualize_regions.py"),
                "--input",
                str(input_directory),
                "--results",
                str(output_directory),
                "--visualizations",
                str(visualization_directory),
            ],
        ),
    )

    for step, command in commands:
        print(f"\n{step}...", flush=True)
        result = subprocess.run(command, cwd=script_directory, check=False)
        if result.returncode != 0:
            print(f"Failed: {step.lower()} (exit code {result.returncode}).")
            return result.returncode

    print("\nAll processing completed successfully.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
