"""Console entry point (`card-guardrail-eval`) delegating to eval/run_eval.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional, Sequence

from card_tc_guardrail.core.config import PROJECT_ROOT


def main(argv: Optional[Sequence[str]] = None) -> int:
    eval_script = PROJECT_ROOT / "eval" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("card_guardrail_run_eval", eval_script)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Evaluation runner not found at {eval_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
