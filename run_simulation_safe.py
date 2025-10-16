# run_simulation_safe.py
import os
import numpy as np
import numpy.typing as npt
from torchvision import datasets, transforms
from client import ClientNode
from server import AggregationServer
from evaluate import predict_dataset, print_metrics
from hdc import HDEncoder
import ssl
import urllib


def create_ssl_context():
    """Create SSL context for downloading MNIST data"""
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
    return ssl_context


def partition_mnist(
    num_clients: int = 5, non_iid: bool = False
) -> tuple[datasets.MNIST, datasets.MNIST, list[npt.NDArray[np.int_]]]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Lambda(lambda x: x.squeeze())]
    )

    # Try to download MNIST with SSL workaround
    try:
        # Set SSL context for urllib
        ssl_context = create_ssl_context()
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ssl_context)
        )
        urllib.request.install_opener(opener)

        # Download datasets
        mnist_train = datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )
        mnist_test = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )
    except Exception as e:
        print(f"Error downloading MNIST: {e}")
        print("Please try one of the following solutions:")
        print("1. Run: pip install certifi")
        print("2. Or set environment variable: export SSL_CERT_DIR=/etc/ssl/certs")
        print("3. Or manually download MNIST to ./data directory")
        raise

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
    print("Starting HDC Federated Learning Simulation")
    print("=" * 50)

    num_clients: int = 5
    rounds: int = 3
    D: int = 5000  # lower for speed; set 10000 for final experiments

    try:
        print("Loading and partitioning MNIST dataset...")
        mnist_train, mnist_test, splits = partition_mnist(
            num_clients=num_clients, non_iid=True
        )
        print(
            f"✓ Dataset loaded: {len(mnist_train)} training samples, {len(mnist_test)} test samples"
        )

    except Exception as e:
        print(f"Failed to load MNIST: {e}")
        print("Please check your internet connection or SSL certificates.")
        return

    # create clients
    print(f"Creating {num_clients} clients...")
    clients: list[ClientNode] = []
    for cid in range(num_clients):
        c = ClientNode(
            client_id=cid, data_indices=splits[cid], dataset=mnist_train, D=D, seed=100
        )
        _ = c.build_local_class_hvs()
        clients.append(c)
        print(f"  Client {cid}: {len(splits[cid])} samples")

    # server
    print("Initializing aggregation server...")
    server = AggregationServer(D=D, model_dir="models")
    updates_dir: str = "updates"
    os.makedirs(updates_dir, exist_ok=True)

    # Simulate federated learning rounds
    print(f"\nStarting {rounds} rounds of federated learning...")

    for r in range(1, rounds + 1):
        print(f"\n=== Round {r} ===")

        # clients create updates
        print("Clients creating local updates...")
        for c in clients:
            pkg = c.create_update_package(round_no=r)
            c.save_package(pkg, updates_dir)

        # server loads updates and aggregates
        print("Server aggregating updates...")
        pkgs = server.load_updates_from_dir(updates_dir)
        _ = server.aggregate(pkgs)
        model_path = server.save_global_model(r)
        print(f"✓ Global model saved: {model_path}")

        # cleanup updates dir for next round
        for f in os.listdir(updates_dir):
            os.remove(os.path.join(updates_dir, f))

    # Evaluate using final global model
    print(f"\n=== Final Evaluation ===")
    global_hvs: dict[int, npt.NDArray[np.int8]] = server.global_class_hvs
    print(
        f"Global model contains HVs for {len(global_hvs)} classes: {sorted(global_hvs.keys())}"
    )

    # For evaluation we need an encoder with same seed/IM as clients
    encoder = HDEncoder(D=D, seed=100)
    encoder.init_item_memory(28 * 28)

    print("Running evaluation on test set...")
    y_true, y_pred = predict_dataset(global_hvs, mnist_test, encoder)

    print(f"\nResults on {len(y_true)} test samples:")
    print_metrics(y_true, y_pred)

    print("\n" + "=" * 50)
    print("✓ Federated learning simulation completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
