# client.py
import numpy as np
import numpy.typing as npt
from typing import Any
from hdc import HDEncoder
import torch
from torchvision import datasets, transforms
import os
import json


class ClientNode:
    def __init__(
        self,
        client_id: int,
        data_indices: npt.NDArray[np.int_],
        dataset: datasets.MNIST,
        D: int = 10000,
        seed: int = 42,
    ):
        self.client_id: int = client_id
        self.data_indices: npt.NDArray[np.int_] = data_indices
        self.dataset: datasets.MNIST = dataset  # torchvision dataset
        self.D: int = D
        self.encoder: HDEncoder = HDEncoder(D=D, seed=seed + client_id)
        self.n_features: int = 28 * 28
        self.encoder.init_item_memory(self.n_features)
        self.class_hvs: dict[
            int, npt.NDArray[np.int8]
        ] = {}  # dict: label -> bundled HV (bipolar)

    def build_local_class_hvs(self) -> dict[int, npt.NDArray[np.int8]]:
        # iterate dataset indices, encode, group by label, bundle per class
        per_class_hvs: dict[int, list[npt.NDArray[np.int8]]] = {}
        for idx in self.data_indices:
            img, label = self.dataset[idx]
            x = np.array(img).reshape(-1) / 255.0
            hv = self.encoder.encode_vector(x)
            per_class_hvs.setdefault(label, []).append(hv)
        # bundle per class
        for label, hvs in per_class_hvs.items():
            self.class_hvs[label] = HDEncoder.bundle(hvs)
        return self.class_hvs

    def create_update_package(self, round_no: int) -> dict[str, Any]:
        # ensure local hvs built
        if not self.class_hvs:
            self.build_local_class_hvs()
        # convert to list serializable
        payload: dict[str, list[int]] = {
            str(int(k)): v.tolist() for k, v in self.class_hvs.items()
        }
        package: dict[str, Any] = {
            "client_id": f"client_{self.client_id}",
            "round": round_no,
            "payload": payload,
        }
        return package

    def save_package(self, package: dict[str, Any], out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        fname = os.path.join(
            out_dir, f"update_client_{self.client_id}_r{package['round']}.json"
        )
        with open(fname, "w") as f:
            json.dump(package, f)
        return fname
