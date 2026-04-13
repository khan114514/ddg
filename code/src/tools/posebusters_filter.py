"""PoseBusters filter/soft constraint wrapper."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import csv
import io
import os
import subprocess


@dataclass
class PoseBustersResult:
    passed: bool
    score: float
    raw: Dict[str, str]


def _parse_bool(val: str) -> Optional[bool]:
    v = val.strip().lower()
    if v in {"true", "t", "1", "yes", "pass"}:
        return True
    if v in {"false", "f", "0", "no", "fail"}:
        return False
    return None


def run_posebusters(
    mol_pred: str,
    protein: Optional[str] = None,
    mol_true: Optional[str] = None,
    outfmt: str = "csv",
    timeout_sec: int = 120,
) -> PoseBustersResult:
    cmd = ["bust", mol_pred, "--outfmt", outfmt]
    if protein:
        cmd += ["-p", protein]
    if mol_true:
        cmd += ["-l", mol_true]

    env = os.environ.copy()
    # Avoid user-site pandas/numpy ABI collisions when bust is installed in conda env.
    env["PYTHONNOUSERSITE"] = "1"
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_sec,
    )
    if result.returncode != 0:
        raise RuntimeError(f"PoseBusters failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")

    if outfmt != "csv":
        # Best-effort: treat any output containing PASS as pass.
        passed = "PASS" in result.stdout.upper()
        return PoseBustersResult(passed=passed, score=1.0 if passed else 0.0, raw={"stdout": result.stdout})

    # Parse CSV output
    reader = csv.DictReader(io.StringIO(result.stdout))
    row = next(reader, None)
    if row is None:
        raise RuntimeError("PoseBusters produced empty output.")

    bool_cols = []
    for k, v in row.items():
        b = _parse_bool(v)
        if b is not None:
            bool_cols.append(b)
    if bool_cols:
        score = sum(bool_cols) / len(bool_cols)
        passed = all(bool_cols)
    else:
        score = 0.0
        passed = False

    return PoseBustersResult(passed=passed, score=score, raw=row)
