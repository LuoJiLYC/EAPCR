from __future__ import annotations

import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    target = Path(__file__).with_name("price_experiments.py")
    extra = sys.argv[1:]
    if extra:
        sys.argv = [str(target), "--only", "P06_weather_pm9", *extra]
    else:
        sys.argv = [
            str(target),
            "--only", "P06_weather_pm9",
            "--seeds", "0,1,2,3,4",
            "--force",
        ]
    runpy.run_path(str(target), run_name="__main__")
