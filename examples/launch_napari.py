"""Launch the unified momia3 MainShell workstation GUI.

Usage: .venv/bin/momia3 gui [PATH]
   or: .venv/bin/python examples/launch_napari.py [PATH]
"""
from __future__ import annotations

import sys


def main() -> None:
    from momia3.gui.shell import launch_shell

    target = sys.argv[1] if len(sys.argv) > 1 else None
    launch_shell(target, exec_app=True)


if __name__ == "__main__":
    main()
