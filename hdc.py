# hdc.py
import numpy as np
import numpy.typing as npt


class HDEncoder:
    def __init__(self, D: int = 10000, seed: int = 42, bipolar: bool = True):
        self.D: int = D
        self.seed: int = seed
        self.bipolar: bool = bipolar
        rng = np.random.RandomState(seed)
        # item memory: one random bipolar vector for each feature index
        self.item_memory: npt.NDArray[np.int8] | None = None
        self.rng: np.random.RandomState = rng

    def init_item_memory(self, n_features: int) -> None:
        # bipolar vectors {-1, +1}
        self.item_memory = self.rng.choice([-1, 1], size=(n_features, self.D)).astype(
            np.int8
        )

    def encode_vector(self, x: npt.NDArray[np.floating]) -> npt.NDArray[np.int8]:
        """
        x: 1D numeric array of length n_features (e.g., 784 flattened pixels normalized)
        returns: HV as bipolar vector (-1 or +1)
        Process: bind IM(f) with scalar x[f] (we use scalar multiplication), then bundle (sum), then sign.
        """
        if self.item_memory is None or x.shape[0] != self.item_memory.shape[0]:
            raise ValueError("Item memory not initialized or size mismatch")
        # Multiply each feature's IM row by the scalar value (centered) and sum
        # center x to have zero mean to avoid bias: x_c = x - mean(x)
        x_c = x - np.mean(x)
        # broadcast multiplication then sum across features
        # result is integer or float; sign to bipolar
        weighted = (self.item_memory.T * x_c).sum(axis=1)  # shape (D,)
        hv = np.sign(weighted)
        # replace zeros with 1
        hv[hv == 0] = 1
        return hv.astype(np.int8)

    @staticmethod
    def bundle(hvs: list[npt.NDArray[np.int8]]) -> npt.NDArray[np.int8]:
        """Bundle (sum) an iterable of bipolar HVs and return bipolar sign vector"""
        s = np.sum(np.stack(hvs, axis=0), axis=0)
        sgn = np.sign(s)
        sgn[sgn == 0] = 1
        return sgn.astype(np.int8)

    @staticmethod
    def similarity(hv1: npt.NDArray[np.int8], hv2: npt.NDArray[np.int8]) -> float:
        """Cosine-like similarity for bipolar vectors -> use normalized dot product"""
        return float(np.dot(hv1, hv2) / (np.linalg.norm(hv1) * np.linalg.norm(hv2)))

    @staticmethod
    def hamming_similarity(
        hv1: npt.NDArray[np.int8], hv2: npt.NDArray[np.int8]
    ) -> float:
        """Normalized Hamming similarity (1 - normalized hamming dist)"""
        return 1.0 - (np.count_nonzero(hv1 != hv2) / hv1.size)
