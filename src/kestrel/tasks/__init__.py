"""
Tasks: what a Nest job runs. Every module in this package is a task, found by name, so
a group adds one by adding a file; nothing lists them.

A task module defines

    HELP: str                          one line for `launch tasks`
    RESOURCES: dict                    nest.remote keywords (gpu, cpu, time, memory)
    def add_arguments(p): ...          its command-line flags (argparse)
    def run(args: dict) -> dict        the remote body; returns plain JSON data
    def save(result, directory) -> None   optional: write records locally afterwards
    def summary(result) -> dict        optional: the lines printed after `wait`
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType


def names() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))


def load(name: str) -> ModuleType:
    if name not in names():
        raise SystemExit(f"unknown task {name!r}; tasks: {', '.join(names())}")
    return importlib.import_module(f"{__name__}.{name}")
