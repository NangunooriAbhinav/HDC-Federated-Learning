# evaluate.py
import numpy as np
import numpy.typing as npt
from typing import Any
from hdc import HDEncoder
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def predict_dataset(
    global_hvs: dict[int, npt.NDArray[np.int8]], dataset: Any, encoder: HDEncoder
) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]:
    y_true = []
    y_pred = []
    labels = sorted(global_hvs.keys())
    hv_list = [global_hvs[lbl] for lbl in labels]
    for i in range(len(dataset)):
        img, label = dataset[i]
        x = np.array(img).reshape(-1) / 255.0
        hv = encoder.encode_vector(x)
        # compute similarity (dot product since bipolar)
        sims = [float(np.dot(hv, ghv)) for ghv in hv_list]
        arg = np.argmax(sims)
        y_true.append(label)
        y_pred.append(labels[arg])
    return np.array(y_true), np.array(y_pred)


def print_metrics(y_true: npt.NDArray[np.int_], y_pred: npt.NDArray[np.int_]) -> None:
    acc = accuracy_score(y_true, y_pred)
    conf = confusion_matrix(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division="warn")
    rec = recall_score(y_true, y_pred, average="macro", zero_division="warn")
    f1 = f1_score(y_true, y_pred, average="macro", zero_division="warn")
    print("Accuracy:", acc)
    print("Precision (macro):", prec)
    print("Recall (macro):", rec)
    print("F1 (macro):", f1)
    print("Confusion matrix:\n", conf)
