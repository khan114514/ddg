"""Wrapper for Boltz inference and affinity extraction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import json
import shutil
import subprocess


@dataclass
class BoltzRunner:
    boltz_cmd: str = "boltz"
    use_msa_server: bool = False
    extra_args: Optional[List[str]] = None

    def ensure_available(self) -> None:
        if shutil.which(self.boltz_cmd) is None:
            raise RuntimeError(
                "Boltz CLI not found. Install via `pip install \"boltz[cuda]\" -U` or set BOLTZ_CMD."
            )

    def predict(self, input_path: str, out_dir: str) -> Path:
        self.ensure_available()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [self.boltz_cmd, "predict", str(input_path), "--out_dir", str(out_dir)]
        if self.use_msa_server:
            cmd.append("--use_msa_server")
        if self.extra_args:
            cmd.extend(self.extra_args)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Boltz failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
        return out_dir

    @staticmethod
    def _search_key(obj: Any, keys: Iterable[str]) -> Optional[float]:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in keys and isinstance(v, (int, float)):
                    return float(v)
                found = BoltzRunner._search_key(v, keys)
                if found is not None:
                    return found
        elif isinstance(obj, list):
            for item in obj:
                found = BoltzRunner._search_key(item, keys)
                if found is not None:
                    return found
        return None

    def parse_affinity(self, out_dir: str) -> float:
        out_dir = Path(out_dir)
        candidates = list(out_dir.rglob("*.json")) + list(out_dir.rglob("*.yaml")) + list(out_dir.rglob("*.yml"))
        keys = {"affinity_pred_value", "affinity", "pred_affinity", "affinity_probability_binary"}
        for path in candidates:
            try:
                if path.suffix == ".json":
                    obj = json.loads(path.read_text())
                else:
                    import yaml
                    obj = yaml.safe_load(path.read_text())
                val = self._search_key(obj, keys)
                if val is not None:
                    return float(val)
            except Exception:
                continue
        raise RuntimeError(f"Failed to locate affinity in Boltz output: {out_dir}")

    def find_structure_files(self, out_dir: str) -> List[Path]:
        out_dir = Path(out_dir)
        files = list(out_dir.rglob("*.pdb")) + list(out_dir.rglob("*.cif")) + list(out_dir.rglob("*.mmcif"))
        return files
