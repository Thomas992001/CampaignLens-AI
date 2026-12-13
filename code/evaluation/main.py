"""Run the saved-output evaluator from the starter entry point."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    code = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(code))
    runpy.run_path(str(code / "evaluate.py"), run_name="__main__")
