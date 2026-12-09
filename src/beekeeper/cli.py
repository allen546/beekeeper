"""`beekeeper <command>`: live (inference process), batch (reference tracker), mirror (copy from the receiver only), weights (fetch and check the model files)."""
from __future__ import annotations

import sys

COMMANDS = {"live": "beekeeper.live_main", "batch": "beekeeper.batch", "mirror": "beekeeper.mirror", "backlog": "beekeeper.live_backlog", "weights": "beekeeper.weights"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: beekeeper {{{'|'.join(COMMANDS)}}} ARGS...", file=sys.stderr)
        return 2
    import importlib
    mod = importlib.import_module(COMMANDS[argv[0]])
    sys.argv = [f"beekeeper {argv[0]}", *argv[1:]]
    r = mod.main(argv[1:]) if argv[0] != "batch" else mod.main()
    return r if isinstance(r, int) else 0
