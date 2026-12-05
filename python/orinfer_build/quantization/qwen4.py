"""Qwen4-35B-A3B E8P conversion entrypoint.

Qwen4-35B-A3B shares the Flash Next weight contract, so it reuses the same
resumable converter. Only the pinned source repository differs; layer bounds
and expert counts are derived from the checkpoint inventory, never restated.
"""

import sys

from orinfer_build.quantization.flash_next import main as convert

DEFAULT_REPO = "Qwen/Qwen4-35B-A3B"


def main():
    argv = sys.argv[1:]
    if not any(a == "--repo" or a.startswith("--repo=") for a in argv):
        argv = [*argv, "--repo", DEFAULT_REPO]
    sys.argv = [sys.argv[0], *argv]
    convert()


if __name__ == "__main__":
    main()
