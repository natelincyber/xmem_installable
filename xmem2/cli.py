"""
CLI entry points for XMem2 package
"""

import sys
import os
import runpy
from pathlib import Path

# Get the package root directory (parent of xmem2 package)
_package_root = Path(__file__).parent.parent.absolute()


def process_video_main():
    """Entry point for process_video CLI"""
    script_path = _package_root / "process_video.py"
    if script_path.exists():
        runpy.run_path(str(script_path), run_name="__main__")
    else:
        print(f"Error: Could not find process_video.py at {script_path}")
        sys.exit(1)


def interactive_demo_main():
    """Entry point for interactive_demo CLI"""
    script_path = _package_root / "interactive_demo.py"
    if script_path.exists():
        runpy.run_path(str(script_path), run_name="__main__")
    else:
        print(f"Error: Could not find interactive_demo.py at {script_path}")
        sys.exit(1)


def import_existing_main():
    """Entry point for import_existing CLI"""
    script_path = _package_root / "import_existing.py"
    if script_path.exists():
        runpy.run_path(str(script_path), run_name="__main__")
    else:
        print(f"Error: Could not find import_existing.py at {script_path}")
        sys.exit(1)


def train_main():
    """Entry point for train CLI"""
    script_path = _package_root / "train.py"
    if script_path.exists():
        runpy.run_path(str(script_path), run_name="__main__")
    else:
        print(f"Error: Could not find train.py at {script_path}")
        sys.exit(1)


def eval_main():
    """Entry point for eval CLI"""
    script_path = _package_root / "eval.py"
    if script_path.exists():
        runpy.run_path(str(script_path), run_name="__main__")
    else:
        print(f"Error: Could not find eval.py at {script_path}")
        sys.exit(1)

