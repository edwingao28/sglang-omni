# SPDX-License-Identifier: Apache-2.0
"""Report Cascade FDX outcomes without uncalibrated performance gates."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.utils.fdx_cascade_ci import run_cascade_fdx_ci
from tests.utils.fdx_ci import collect_outcomes


@pytest.mark.benchmark
def test_cascade_fdx_calibration() -> None:
    """Keep the observed interruption, false-stop and coverage counts for calibration."""
    fdx_work = Path(os.environ["OMNI_CI_HOME"]) / "fdx-cascade"
    playback = os.environ["FDX_CASCADE_PLAYBACK"]
    run_name = os.environ.get("FDX_CASCADE_RUN_NAME", "ci")
    concurrency = int(os.environ.get("FDX_CASCADE_CONCURRENCY", "8"))
    report = run_cascade_fdx_ci(fdx_work, playback, run_name, concurrency)
    outcomes = collect_outcomes(report)
    run_dir = fdx_work / "runs" / run_name
    (run_dir / "outcomes.json").write_text(
        json.dumps(
            {
                name: dict(count=outcome.count, n=outcome.n)
                for name, outcome in outcomes.items()
            },
            indent=2,
        )
        + "\n"
    )
    for name, outcome in outcomes.items():
        print(f"  {name:20} {outcome.count}/{outcome.n}")
