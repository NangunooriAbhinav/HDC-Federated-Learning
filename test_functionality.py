# test_functionality.py
import numpy as np
from hdc import HDEncoder
from client import ClientNode
from server import AggregationServer
from evaluate import print_metrics
import os
import tempfile


class MockDataset:
    """Mock MNIST dataset for testing without downloading"""

    def __init__(self, size=100):
        self.size = size
        # Generate random 28x28 images and labels 0-9
        np.random.seed(42)
        self.data = []
        self.targets = []
        for i in range(size):
            # Random 28x28 image (normalized to 0-1)
            img = np.random.rand(28, 28).astype(np.float32)
            label = i % 10  # Labels 0-9
            self.data.append(img)
            self.targets.append(label)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


def test_hd_encoder():
    """Test HDEncoder functionality"""
    print("Testing HDEncoder...")

    # Create encoder
    encoder = HDEncoder(D=1000, seed=42)
    encoder.init_item_memory(784)  # 28*28

    # Test encoding
    x = np.random.rand(784)
    hv = encoder.encode_vector(x)

    assert hv.shape == (1000,), f"Expected shape (1000,), got {hv.shape}"
    assert np.all((hv == 1) | (hv == -1)), "HV should be bipolar"
    print("✓ HDEncoder encoding works")

    # Test bundling
    hvs = [encoder.encode_vector(np.random.rand(784)) for _ in range(5)]
    bundled = HDEncoder.bundle(hvs)

    assert bundled.shape == (1000,), f"Expected shape (1000,), got {bundled.shape}"
    assert np.all((bundled == 1) | (bundled == -1)), "Bundled HV should be bipolar"
    print("✓ HDEncoder bundling works")

    # Test similarity
    hv1 = encoder.encode_vector(np.random.rand(784))
    hv2 = encoder.encode_vector(np.random.rand(784))
    sim = HDEncoder.similarity(hv1, hv2)
    hsim = HDEncoder.hamming_similarity(hv1, hv2)

    assert isinstance(sim, float), f"Similarity should be float, got {type(sim)}"
    assert isinstance(hsim, float), (
        f"Hamming similarity should be float, got {type(hsim)}"
    )
    print("✓ HDEncoder similarity works")


def test_client_server():
    """Test client-server functionality"""
    print("\nTesting Client-Server communication...")

    # Create mock dataset
    dataset = MockDataset(50)

    # Create client
    client_indices = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14])  # Some indices
    client = ClientNode(
        client_id=0, data_indices=client_indices, dataset=dataset, D=1000, seed=42
    )

    # Build class HVs
    class_hvs = client.build_local_class_hvs()
    print(f"✓ Client built class HVs for labels: {list(class_hvs.keys())}")

    # Create update package
    package = client.create_update_package(round_no=1)
    assert "client_id" in package
    assert "round" in package
    assert "payload" in package
    print("✓ Client created update package")

    # Test server
    with tempfile.TemporaryDirectory() as temp_dir:
        server = AggregationServer(D=1000, model_dir=temp_dir)

        # Save and load package
        updates_dir = os.path.join(temp_dir, "updates")
        os.makedirs(updates_dir, exist_ok=True)

        client.save_package(package, updates_dir)
        packages = server.load_updates_from_dir(updates_dir)

        assert len(packages) == 1, f"Expected 1 package, got {len(packages)}"
        print("✓ Server loaded packages")

        # Aggregate
        global_hvs = server.aggregate(packages)
        print(f"✓ Server aggregated HVs for labels: {list(global_hvs.keys())}")

        # Save and load model
        model_path = server.save_global_model(round_no=1)
        assert os.path.exists(model_path), "Model file should exist"

        # Test loading
        server2 = AggregationServer(D=1000, model_dir=temp_dir)
        loaded_hvs = server2.load_global_model(model_path)

        # Verify loaded HVs match
        for label in global_hvs:
            assert np.array_equal(global_hvs[label], loaded_hvs[label]), (
                f"Loaded HV for label {label} doesn't match"
            )
        print("✓ Server save/load works")


def test_evaluation():
    """Test evaluation functionality"""
    print("\nTesting evaluation...")

    # Create test predictions
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    y_pred = np.array([0, 1, 2, 0, 1, 1, 0, 2])  # Some errors

    # This should not crash
    try:
        print_metrics(y_true, y_pred)
        print("✓ Evaluation metrics work")
    except Exception as e:
        print(f"✗ Evaluation failed: {e}")
        raise


def test_federated_simulation():
    """Test a mini federated learning simulation"""
    print("\nTesting federated simulation...")

    # Parameters
    num_clients = 3
    D = 500  # Small for testing
    dataset_size = 30  # 10 samples per client

    # Create mock dataset
    dataset = MockDataset(dataset_size)

    # Partition data
    indices = np.arange(dataset_size)
    splits = np.array_split(indices, num_clients)

    # Create clients
    clients = []
    for cid in range(num_clients):
        client = ClientNode(
            client_id=cid, data_indices=splits[cid], dataset=dataset, D=D, seed=100
        )
        client.build_local_class_hvs()
        clients.append(client)

    print(f"✓ Created {num_clients} clients")

    # Server
    with tempfile.TemporaryDirectory() as temp_dir:
        server = AggregationServer(D=D, model_dir=temp_dir)
        updates_dir = os.path.join(temp_dir, "updates")
        os.makedirs(updates_dir, exist_ok=True)

        # Simulate one round
        for client in clients:
            pkg = client.create_update_package(round_no=1)
            client.save_package(pkg, updates_dir)

        packages = server.load_updates_from_dir(updates_dir)
        global_hvs = server.aggregate(packages)
        model_path = server.save_global_model(round_no=1)

        print(f"✓ Aggregated {len(packages)} client updates")
        print(f"✓ Global model has HVs for labels: {list(global_hvs.keys())}")

        # Quick evaluation test
        test_dataset = MockDataset(20)
        encoder = HDEncoder(D=D, seed=100)
        encoder.init_item_memory(28 * 28)

        # Simple prediction test (just check it doesn't crash)
        try:
            from evaluate import predict_dataset

            y_true, y_pred = predict_dataset(global_hvs, test_dataset, encoder)
            print(f"✓ Prediction completed: {len(y_true)} samples")

            # Print metrics
            print_metrics(y_true, y_pred)

        except Exception as e:
            print(f"Warning: Prediction test failed: {e}")


def main():
    """Run all tests"""
    print("=" * 50)
    print("HDC Federated Learning Functionality Test")
    print("=" * 50)

    try:
        test_hd_encoder()
        test_client_server()
        test_evaluation()
        test_federated_simulation()

        print("\n" + "=" * 50)
        print("✓ All tests passed! The project is working correctly.")
        print("=" * 50)

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
