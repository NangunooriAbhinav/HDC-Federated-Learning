# run_demo_presentation.py
import os
import numpy as np
import numpy.typing as npt
import time
from datetime import datetime
from torchvision import datasets, transforms
from client import ClientNode
from server import AggregationServer
from evaluate import predict_dataset, print_metrics
from hdc import HDEncoder
from visualizations import HDCVisualizer
import json
import ssl
import urllib
from typing import Dict, List, Any, Tuple


class EnhancedFederatedSimulation:
    """Enhanced federated learning simulation with comprehensive tracking"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.metrics_history = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "training_time": [],
            "comm_overhead": [],
            "round_times": [],
        }
        self.client_data = {}
        self.visualizer = HDCVisualizer("presentation_plots")
        self.experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def setup_ssl_context(self):
        """Setup SSL context for MNIST download"""
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ssl_context)
        )
        urllib.request.install_opener(opener)

    def load_and_partition_data(
        self,
    ) -> Tuple[datasets.MNIST, datasets.MNIST, List[npt.NDArray[np.int_]]]:
        """Load and partition MNIST dataset"""
        print("🔄 Loading MNIST dataset...")

        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Lambda(lambda x: x.squeeze())]
        )

        try:
            self.setup_ssl_context()
            mnist_train = datasets.MNIST(
                root="./data", train=True, download=True, transform=transform
            )
            mnist_test = datasets.MNIST(
                root="./data", train=False, download=True, transform=transform
            )
        except Exception as e:
            print(f"❌ Error downloading MNIST: {e}")
            print("💡 Using mock data for demonstration...")
            return self.create_mock_datasets()

        print(
            f"✅ Dataset loaded: {len(mnist_train)} train, {len(mnist_test)} test samples"
        )

        # Partition data
        return self.partition_dataset(mnist_train, mnist_test)

    def create_mock_datasets(self):
        """Create mock datasets for demonstration when MNIST fails"""

        class MockDataset:
            def __init__(self, size, seed=42):
                np.random.seed(seed)
                self.data = []
                self.targets = []
                for i in range(size):
                    img = np.random.rand(28, 28).astype(np.float32)
                    label = i % 10
                    self.data.append(img)
                    self.targets.append(label)

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx], self.targets[idx]

        print("📝 Created mock MNIST dataset for demonstration")
        mnist_train = MockDataset(6000, seed=42)
        mnist_test = MockDataset(1000, seed=123)

        return self.partition_dataset(mnist_train, mnist_test)

    def partition_dataset(
        self, train_data, test_data
    ) -> Tuple[Any, Any, List[npt.NDArray[np.int_]]]:
        """Partition dataset among clients"""
        num_clients = self.config["num_clients"]
        non_iid = self.config.get("non_iid", True)

        n = len(train_data)
        indices = np.arange(n)

        if not non_iid:
            print("📊 Creating IID data distribution...")
            np.random.shuffle(indices)
            splits = np.array_split(indices, num_clients)
        else:
            print("📊 Creating Non-IID data distribution...")
            # Group by labels for non-IID distribution
            try:
                targets = np.array(train_data.targets)
            except:
                targets = np.array([train_data[i][1] for i in range(len(train_data))])

            label_indices = {i: np.where(targets == i)[0] for i in range(10)}

            splits_temp = [[] for _ in range(num_clients)]
            for label, idxs in label_indices.items():
                # Distribute each label's data among clients (some clients get more of certain digits)
                client_weights = np.random.exponential(1, num_clients)
                client_weights = client_weights / client_weights.sum()

                start_idx = 0
                for i, weight in enumerate(client_weights):
                    end_idx = start_idx + int(weight * len(idxs))
                    if i == num_clients - 1:  # Last client gets remainder
                        end_idx = len(idxs)
                    splits_temp[i].extend(idxs[start_idx:end_idx])
                    start_idx = end_idx

            splits = [np.array(s) for s in splits_temp]

        return train_data, test_data, splits

    def initialize_clients(self, dataset, splits) -> List[ClientNode]:
        """Initialize client nodes with data and collect metadata"""
        print(f"🚀 Initializing {self.config['num_clients']} clients...")

        clients = []
        for cid in range(self.config["num_clients"]):
            client = ClientNode(
                client_id=cid,
                data_indices=splits[cid],
                dataset=dataset,
                D=self.config["hdc_dimension"],
                seed=self.config["seed"] + cid,
            )

            # Collect client metadata
            try:
                targets = [dataset[idx][1] for idx in splits[cid]]
                class_dist = {i: targets.count(i) for i in range(10)}
            except:
                class_dist = {i: len(splits[cid]) // 10 for i in range(10)}

            self.client_data[cid] = {
                "data_size": len(splits[cid]),
                "class_dist": class_dist,
                "participation": [],
                "local_accuracy": 0.0,
            }

            clients.append(client)
            print(f"  Client {cid}: {len(splits[cid])} samples")

        return clients

    def run_federated_round(
        self,
        round_no: int,
        clients: List[ClientNode],
        server: AggregationServer,
        updates_dir: str,
    ) -> Dict[str, float]:
        """Run a single federated learning round with detailed tracking"""
        round_start_time = time.time()

        print(f"\n🔄 Round {round_no} - Training Phase")

        # Client training phase
        participating_clients = []
        total_comm_size = 0

        for client in clients:
            client_start_time = time.time()

            # Build local model
            local_hvs = client.build_local_class_hvs()

            # Create and save update package
            package = client.create_update_package(round_no)
            client.save_package(package, updates_dir)

            # Calculate communication overhead (approximate)
            package_size = (
                sum(len(str(v)) for v in package["payload"].values()) / 1024
            )  # KB
            total_comm_size += package_size

            # Track participation
            self.client_data[client.client_id]["participation"].append(1)
            participating_clients.append(client.client_id)

            client_time = time.time() - client_start_time
            print(
                f"  Client {client.client_id}: {len(local_hvs)} classes, {client_time:.2f}s"
            )

        print(f"📡 Communication overhead: {total_comm_size:.2f} KB")

        # Server aggregation phase
        print(f"🔄 Round {round_no} - Aggregation Phase")
        agg_start_time = time.time()

        packages = server.load_updates_from_dir(updates_dir)
        global_hvs = server.aggregate(packages)
        model_path = server.save_global_model(round_no)

        agg_time = time.time() - agg_start_time
        print(f"  Aggregated {len(packages)} updates in {agg_time:.2f}s")
        print(f"  Global model: {len(global_hvs)} classes")

        # Cleanup for next round
        for f in os.listdir(updates_dir):
            os.remove(os.path.join(updates_dir, f))

        round_time = time.time() - round_start_time

        return {
            "round_time": round_time,
            "comm_overhead": total_comm_size / 1024,  # MB
            "participating_clients": len(participating_clients),
            "global_classes": len(global_hvs),
        }

    def evaluate_global_model(
        self, server: AggregationServer, test_dataset
    ) -> Dict[str, float]:
        """Evaluate the global model and return detailed metrics"""
        print("\n📊 Evaluating Global Model...")

        # Create encoder for evaluation
        encoder = HDEncoder(D=self.config["hdc_dimension"], seed=self.config["seed"])
        encoder.init_item_memory(28 * 28)

        # Get predictions
        eval_start_time = time.time()
        y_true, y_pred = predict_dataset(server.global_class_hvs, test_dataset, encoder)
        eval_time = time.time() - eval_start_time

        # Calculate detailed metrics
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
        )

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true, y_pred, average="macro", zero_division="warn"
            ),
            "recall": recall_score(
                y_true, y_pred, average="macro", zero_division="warn"
            ),
            "f1": f1_score(y_true, y_pred, average="macro", zero_division="warn"),
            "eval_time": eval_time,
            "test_samples": len(y_true),
        }

        print(f"🎯 Test Results ({len(y_true)} samples, {eval_time:.2f}s):")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")

        return metrics

    def run_complete_simulation(self) -> Dict[str, Any]:
        """Run the complete federated learning simulation"""
        simulation_start = time.time()

        print("🎯 HDC Federated Learning Simulation")
        print("=" * 60)
        print(f"📋 Configuration:")
        print(f"  Clients: {self.config['num_clients']}")
        print(f"  Rounds: {self.config['num_rounds']}")
        print(f"  HDC Dimension: {self.config['hdc_dimension']}")
        print(f"  Non-IID: {self.config.get('non_iid', True)}")
        print("=" * 60)

        # Load and partition data
        train_data, test_data, splits = self.load_and_partition_data()

        # Initialize components
        clients = self.initialize_clients(train_data, splits)
        server = AggregationServer(D=self.config["hdc_dimension"], model_dir="models")

        # Setup directories
        updates_dir = "updates"
        os.makedirs(updates_dir, exist_ok=True)

        # Run federated rounds
        print(f"\n🔄 Starting {self.config['num_rounds']} federated rounds...")

        for round_no in range(1, self.config["num_rounds"] + 1):
            round_metrics = self.run_federated_round(
                round_no, clients, server, updates_dir
            )

            # Evaluate after each round
            eval_metrics = self.evaluate_global_model(server, test_data)

            # Store metrics
            self.metrics_history["accuracy"].append(eval_metrics["accuracy"])
            self.metrics_history["precision"].append(eval_metrics["precision"])
            self.metrics_history["recall"].append(eval_metrics["recall"])
            self.metrics_history["f1"].append(eval_metrics["f1"])
            self.metrics_history["training_time"].append(round_metrics["round_time"])
            self.metrics_history["comm_overhead"].append(round_metrics["comm_overhead"])
            self.metrics_history["round_times"].append(round_metrics["round_time"])

            print(
                f"✅ Round {round_no} completed in {round_metrics['round_time']:.2f}s"
            )

        # Final evaluation
        final_metrics = self.evaluate_global_model(server, test_data)

        total_time = time.time() - simulation_start
        print(f"\n🏁 Simulation completed in {total_time:.2f}s")

        # Prepare experiment data
        experiment_data = {
            "experiment_id": self.experiment_id,
            "config": self.config,
            "metrics_history": self.metrics_history,
            "client_data": self.client_data,
            "final_metrics": final_metrics,
            "global_hvs": server.global_class_hvs,
            "total_time": total_time,
            "num_clients": self.config["num_clients"],
            "num_rounds": self.config["num_rounds"],
            "hdc_dimension": self.config["hdc_dimension"],
            "non_iid": self.config.get("non_iid", True),
        }

        return experiment_data

    def generate_presentation_materials(
        self, experiment_data: Dict[str, Any]
    ) -> Dict[str, str]:
        """Generate all presentation materials"""
        print("\n🎨 Generating presentation materials...")

        # Generate visualizations
        plot_files = self.visualizer.generate_dashboard_plots(experiment_data)

        # Generate summary report
        summary_file = self.visualizer.create_presentation_summary(experiment_data)

        # Save experiment data
        data_file = f"presentation_plots/experiment_data_{self.experiment_id}.json"

        # Convert numpy arrays to lists for JSON serialization
        json_data = experiment_data.copy()
        if "global_hvs" in json_data:
            json_data["global_hvs"] = {
                str(k): v.tolist() if hasattr(v, "tolist") else v
                for k, v in json_data["global_hvs"].items()
            }

        with open(data_file, "w") as f:
            json.dump(json_data, f, indent=2, default=str)

        all_files = {
            "summary_report": summary_file,
            "experiment_data": data_file,
            **plot_files,
        }

        print("✅ Generated presentation materials:")
        for name, path in all_files.items():
            print(f"  📄 {name}: {path}")

        return all_files


def create_demo_config() -> Dict[str, Any]:
    """Create demonstration configuration"""
    return {
        "num_clients": 5,
        "num_rounds": 3,
        "hdc_dimension": 5000,
        "seed": 42,
        "non_iid": True,
        "dataset": "MNIST",
    }


def run_presentation_demo():
    """Run the complete presentation demo"""
    print("🎯 HDC Federated Learning - Presentation Demo")
    print("=" * 70)

    # Configuration
    config = create_demo_config()

    # Run simulation
    simulator = EnhancedFederatedSimulation(config)
    experiment_data = simulator.run_complete_simulation()

    # Generate presentation materials
    presentation_files = simulator.generate_presentation_materials(experiment_data)

    # Print summary for presentation
    print("\n" + "=" * 70)
    print("🎊 PRESENTATION DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    final_metrics = experiment_data["final_metrics"]
    print(f"🏆 FINAL RESULTS:")
    print(f"  📊 Accuracy:  {final_metrics['accuracy']:.3f}")
    print(f"  📊 Precision: {final_metrics['precision']:.3f}")
    print(f"  📊 Recall:    {final_metrics['recall']:.3f}")
    print(f"  📊 F1-Score:  {final_metrics['f1']:.3f}")

    print(f"\n📁 All presentation materials saved in: presentation_plots/")
    print(f"📋 Use the generated plots and summary for your presentation!")
    print("=" * 70)

    return presentation_files


def main():
    """Main entry point"""
    try:
        presentation_files = run_presentation_demo()
        return presentation_files
    except KeyboardInterrupt:
        print("\n⚠️  Simulation interrupted by user")
    except Exception as e:
        print(f"❌ Error during simulation: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
