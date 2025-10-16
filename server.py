# server.py
import numpy as np
import numpy.typing as npt
from typing import Any
import json
import os


class AggregationServer:
    def __init__(self, D: int = 10000, model_dir: str = "models"):
        self.D: int = D
        self.global_class_hvs: dict[
            int, npt.NDArray[np.int8]
        ] = {}  # label -> bipolar hv
        self.model_dir: str = model_dir
        os.makedirs(model_dir, exist_ok=True)

    def load_updates_from_dir(self, updates_dir: str) -> list[dict[str, Any]]:
        """Reads all json update packages in a directory and returns dict of client packages"""
        pkgs: list[dict[str, Any]] = []
        for fname in os.listdir(updates_dir):
            if fname.endswith(".json"):
                path = os.path.join(updates_dir, fname)
                with open(path, "r") as f:
                    pkgs.append(json.load(f))
        return pkgs

    def aggregate(
        self, update_packages: list[dict[str, Any]]
    ) -> dict[int, npt.NDArray[np.int8]]:
        # collect per-class lists
        per_class_collect: dict[str, list[npt.NDArray[np.int8]]] = {}
        for pkg in update_packages:
            payload = pkg["payload"]
            for lbl, hv_list in payload.items():
                hv = np.array(hv_list, dtype=np.int8)
                per_class_collect.setdefault(lbl, []).append(hv)
        # for each class, bundle (sum sign)
        for lbl, hvs in per_class_collect.items():
            s = np.sum(np.stack(hvs, axis=0), axis=0)
            sgn = np.sign(s)
            sgn[sgn == 0] = 1
            self.global_class_hvs[int(lbl)] = sgn.astype(np.int8)
        return self.global_class_hvs

    def save_global_model(self, round_no: int) -> str:
        path = os.path.join(self.model_dir, f"global_model_r{round_no}.npz")
        data_dict = {str(k): v for k, v in self.global_class_hvs.items()}
        np.savez_compressed(path, **data_dict)
        return path

    def load_global_model(self, path: str) -> dict[int, npt.NDArray[np.int8]]:
        data = np.load(path, allow_pickle=True)
        self.global_class_hvs = {int(k): data[k] for k in data.files}
        return self.global_class_hvs
