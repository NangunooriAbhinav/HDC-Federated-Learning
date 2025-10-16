# run_simulation.py
import os
import numpy as np
import numpy.typing as npt
from typing import Union
from torchvision import datasets, transforms
from client import ClientNode
from server import AggregationServer
from evaluate import predict_dataset, print_metrics
from hdc import HDEncoder


def partition_mnist(
    num_clients: int = 5, non_iid: bool = False
) -> tuple[datasets.MNIST, datasets.MNIST, list[npt.NDArray[np.int_]]]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Lambda(lambda x: x.squeeze())]
    )
    mnist_train = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    mnist_test = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    n = len(mnist_train)
    indices = np.arange(n)
    if not non_iid:
        np.random.shuffle(indices)
        splits = np.array_split(indices, num_clients)
    else:
        # simple non-IID: split by label blocks
        label_indices: dict[int, npt.NDArray[np.int_]] = {
            i: np.where(np.array(mnist_train.targets) == i)[0] for i in range(10)
        }
        splits_temp: list[list[int]] = [[] for _ in range(num_clients)]
        for lbl, idxs in label_indices.items():
            # distribute label blocks round-robin
            for i, idx in enumerate(idxs):
                splits_temp[i % num_clients].append(idx)
        splits = [np.array(s) for s in splits_temp]
        return mnist_train, mnist_test, splits
    return mnist_train, mnist_test, splits


def main() -> None:
    num_clients: int = 5
    rounds: int = 3
    D: int = 5000  # lower for speed; set 10000 for final experiments
    mnist_train, mnist_test, splits = partition_mnist(
        num_clients=num_clients, non_iid=True
    )
    # create clients
    clients: list[ClientNode] = []
    for cid in range(num_clients):
        c = ClientNode(
            client_id=cid, data_indices=splits[cid], dataset=mnist_train, D=D, seed=100
        )
        _ = c.build_local_class_hvs()
        clients.append(c)
    # server
    server = AggregationServer(D=D, model_dir="models")
    updates_dir: str = "updates"
    os.makedirs(updates_dir, exist_ok=True)
    # Simulate R rounds
    for r in range(1, rounds + 1):
        print(f"\n=== Round {r} ===")
        # clients create updates
        for c in clients:
            pkg = c.create_update_package(round_no=r)
            c.save_package(pkg, updates_dir)
        # server loads updates and aggregates
        pkgs = server.load_updates_from_dir(updates_dir)
        _ = server.aggregate(pkgs)
        model_path = server.save_global_model(r)
        print("Saved global model:", model_path)
        # cleanup updates dir for next round
        for f in os.listdir(updates_dir):
            os.remove(os.path.join(updates_dir, f))
    # Evaluate using final global model
    global_hvs: dict[int, npt.NDArray[np.int8]] = server.global_class_hvs
    # For evaluation we need an encoder with same seed/IM as clients - simplest: instantiate new encoder and init IM with server seed (approx)
    encoder = HDEncoder(D=D, seed=100)
    encoder.init_item_memory(28 * 28)
    y_true, y_pred = predict_dataset(global_hvs, mnist_test, encoder)
    print_metrics(y_true, y_pred)


if __name__ == "__main__":
    main()
