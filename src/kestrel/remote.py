"""The one function Nest runs for every task (module level, so it pickles by name)."""

from __future__ import annotations

import json
import traceback


def run_task(task: str, args: dict, commit: str | None = None) -> dict:
    from kestrel import tasks
    from kestrel.smoke import node_facts

    record: dict = {"task": task, "args": args, "commit": commit}
    try:
        record["node"] = node_facts()
        args = {**args, "_commit": commit}
        record["result"] = tasks.load(task).run(args)
        record["ok"] = bool(record["result"].get("ok", True))
    except Exception:
        record["ok"] = False
        record["error"] = traceback.format_exc()[-8000:]
        print(record["error"], flush=True)
    # Plain JSON only: the submitting side may lack torch/numpy to unpickle with.
    return json.loads(json.dumps(record, default=str))
