"""Wrapper for Protenix K-seed structure sampling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional
import os
import shutil
import subprocess
import shlex


@dataclass
class ProtenixRunner:
    protenix_cmd: str = "protenix"
    use_msa_server: bool = False
    extra_args: Optional[List[str]] = None

    def ensure_available(self) -> None:
        if shutil.which(self.protenix_cmd) is None:
            raise RuntimeError(
                "Protenix CLI not found. Install via `pip install protenix` or set PROTENIX_CMD."
            )

    def sample_k(self, input_json: str, out_dir: str, seeds: Iterable[int]) -> List[Path]:
        self.ensure_available()
        out_paths = []
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.setdefault("PYTHONNOUSERSITE", "1")
        extra = list(self.extra_args or [])
        env_extra = env.get("PROTENIX_EXTRA_ARGS", "")
        if env_extra:
            extra.extend(shlex.split(env_extra))
        for seed in seeds:
            seed_dir = out_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                self.protenix_cmd,
                "predict",
                "--input",
                str(input_json),
                "--out_dir",
                str(seed_dir),
                "--seeds",
                str(seed),
            ]
            if not any(arg == "--use_default_params" for arg in extra):
                cmd.extend(["--use_default_params", "true"])
            if not any(arg == "--use_msa" for arg in extra):
                cmd.extend(["--use_msa", "false"])
            if self.use_msa_server and not any(arg == "--use_msa_server" for arg in extra):
                cmd.append("--use_msa_server")
            if extra:
                cmd.extend(extra)
            result = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Protenix failed (seed={seed}).\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
                )
            out_paths.append(seed_dir)
        return out_paths
