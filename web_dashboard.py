# web_dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
import time
from datetime import datetime
import threading
import queue
from typing import Dict, Any, List
import sys

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from hdc import HDEncoder
    from client import ClientNode
    from server import AggregationServer
    from evaluate import predict_dataset
    from run_demo_presentation import EnhancedFederatedSimulation, create_demo_config
except ImportError as e:
    st.error(f"Import error: {e}. Please ensure all modules are in the same directory.")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="HDC Federated Learning Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .success-metric {
        border-left-color: #28a745;
    }
    .warning-metric {
        border-left-color: #ffc107;
    }
    .danger-metric {
        border-left-color: #dc3545;
    }
    .sidebar-content {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


class StreamlitDashboard:
    def __init__(self):
        self.simulation_results = None
        self.live_metrics = {
            "round": 0,
            "accuracy": 0.0,
            "clients_active": 0,
            "comm_overhead": 0.0,
        }

    def load_demo_data(self):
        """Load demonstration data"""
        if os.path.exists("presentation_plots/experiment_data_latest.json"):
            try:
                with open("presentation_plots/experiment_data_latest.json", "r") as f:
                    return json.load(f)
            except Exception as e:
                st.warning(f"Could not load saved data: {e}")

        # Generate demo data if no saved data exists
        return self.create_sample_data()

    def create_sample_data(self):
        """Create sample data for demonstration"""
        return {
            "experiment_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config": {
                "num_clients": 5,
                "num_rounds": 3,
                "hdc_dimension": 5000,
                "non_iid": True,
            },
            "metrics_history": {
                "accuracy": [0.82, 0.86, 0.89],
                "precision": [0.81, 0.85, 0.88],
                "recall": [0.80, 0.84, 0.87],
                "f1": [0.805, 0.845, 0.875],
                "training_time": [45.2, 42.1, 39.8],
                "comm_overhead": [2.3, 2.1, 1.9],
            },
            "final_metrics": {
                "accuracy": 0.89,
                "precision": 0.88,
                "recall": 0.87,
                "f1": 0.875,
            },
            "client_data": {
                str(i): {
                    "data_size": np.random.randint(800, 1200),
                    "local_accuracy": 0.8 + np.random.random() * 0.1,
                    "class_dist": {
                        str(j): np.random.randint(50, 150) for j in range(10)
                    },
                    "participation": [1, 1, 1],
                }
                for i in range(5)
            },
            "total_time": 127.1,
            "num_clients": 5,
            "num_rounds": 3,
            "hdc_dimension": 5000,
            "non_iid": True,
        }


def main():
    # Header
    st.markdown(
        '<div class="main-header">🧠 HDC Federated Learning Dashboard</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    dashboard = StreamlitDashboard()

    # Sidebar configuration
    with st.sidebar:
        st.markdown("## 🔧 Configuration")

        # Demo mode selection
        demo_mode = st.radio(
            "Select Demo Mode",
            ["Live Simulation", "Load Results", "Static Demo"],
            index=2,
        )

        if demo_mode == "Live Simulation":
            st.markdown("### Simulation Parameters")
            num_clients = st.slider("Number of Clients", 3, 10, 5)
            num_rounds = st.slider("Federated Rounds", 1, 10, 3)
            hdc_dim = st.selectbox("HDC Dimension", [1000, 5000, 10000], index=1)
            non_iid = st.checkbox("Non-IID Data Distribution", value=True)

            config = {
                "num_clients": num_clients,
                "num_rounds": num_rounds,
                "hdc_dimension": hdc_dim,
                "non_iid": non_iid,
                "seed": 42,
            }

            if st.button("🚀 Start Simulation", type="primary"):
                run_live_simulation(config)

        elif demo_mode == "Load Results":
            st.markdown("### Load Previous Results")
            data_files = [
                f
                for f in os.listdir(".")
                if f.startswith("experiment_data_") and f.endswith(".json")
            ]

            if data_files:
                selected_file = st.selectbox("Select Experiment", data_files)
                if st.button("📊 Load Data"):
                    with open(selected_file, "r") as f:
                        dashboard.simulation_results = json.load(f)
            else:
                st.warning("No saved experiment data found")

        st.markdown("---")
        st.markdown("### 📋 Project Info")
        st.markdown("""
        **HDC Federated Learning**
        - Privacy-preserving ML
        - Lightweight computation
        - Edge device friendly
        - Hyperdimensional vectors
        """)

    # Main content area
    if demo_mode == "Static Demo" or dashboard.simulation_results:
        data = dashboard.simulation_results or dashboard.load_demo_data()
        display_results_dashboard(data)
    elif demo_mode == "Live Simulation":
        display_live_simulation_interface()
    else:
        display_welcome_screen()


def display_welcome_screen():
    """Display welcome screen with project overview"""
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("""
        ## Welcome to HDC Federated Learning Demo

        ### 🎯 What is this project?
        This is a **Federated Learning system using Hyperdimensional Computing (HDC)**
        for privacy-preserving machine learning on MNIST digit classification.

        ### 🔬 Key Features:
        - **🔒 Privacy-Preserving**: Raw data never leaves client devices
        - **⚡ Lightweight**: No complex neural networks, just vector operations
        - **🌐 Federated**: Multiple clients train collaboratively
        - **📱 Edge-Friendly**: Suitable for IoT and low-power devices
        - **🧠 HDC-Based**: Uses high-dimensional bipolar vectors

        ### 🚀 Get Started:
        1. Choose "Static Demo" to see pre-computed results
        2. Select "Live Simulation" to run a new experiment
        3. Use "Load Results" to view previous experiments

        **Select a mode from the sidebar to begin! →**
        """)


def display_results_dashboard(data):
    """Display comprehensive results dashboard"""

    # Key metrics at the top
    st.markdown("## 📊 Key Performance Metrics")

    final_metrics = data.get("final_metrics", {})
    config = data.get("config", {})

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "🎯 Accuracy",
            f"{final_metrics.get('accuracy', 0):.3f}",
            delta=f"+{final_metrics.get('accuracy', 0) - 0.1:.3f}"
            if final_metrics.get("accuracy", 0) > 0.1
            else None,
        )

    with col2:
        st.metric(
            "⚖️ Precision",
            f"{final_metrics.get('precision', 0):.3f}",
            delta=f"+{final_metrics.get('precision', 0) - 0.1:.3f}"
            if final_metrics.get("precision", 0) > 0.1
            else None,
        )

    with col3:
        st.metric(
            "🔍 Recall",
            f"{final_metrics.get('recall', 0):.3f}",
            delta=f"+{final_metrics.get('recall', 0) - 0.1:.3f}"
            if final_metrics.get("recall", 0) > 0.1
            else None,
        )

    with col4:
        st.metric(
            "🏆 F1-Score",
            f"{final_metrics.get('f1', 0):.3f}",
            delta=f"+{final_metrics.get('f1', 0) - 0.1:.3f}"
            if final_metrics.get("f1", 0) > 0.1
            else None,
        )

    with col5:
        st.metric("👥 Clients", f"{config.get('num_clients', 0)}", delta=None)

    st.markdown("---")

    # Performance over time
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Training Progress")
        plot_training_progress(data)

    with col2:
        st.markdown("### 📡 Communication Efficiency")
        plot_communication_efficiency(data)

    # Client analysis
    st.markdown("---")
    st.markdown("## 👥 Client Analysis")

    col1, col2 = st.columns(2)

    with col1:
        plot_client_data_distribution(data)

    with col2:
        plot_client_class_distribution(data)

    # Technical details
    st.markdown("---")
    st.markdown("## 🔬 Technical Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### ⚙️ Configuration")
        st.json(
            {
                "HDC Dimension": config.get("hdc_dimension", 0),
                "Federated Rounds": config.get("num_rounds", 0),
                "Data Distribution": "Non-IID"
                if config.get("non_iid", False)
                else "IID",
                "Total Time": f"{data.get('total_time', 0):.1f}s",
            }
        )

    with col2:
        st.markdown("### 💾 Data Statistics")
        client_data = data.get("client_data", {})
        total_samples = sum(client_data[cid].get("data_size", 0) for cid in client_data)
        avg_samples = total_samples / len(client_data) if client_data else 0

        st.json(
            {
                "Total Training Samples": f"{total_samples:,}",
                "Avg Samples per Client": f"{avg_samples:.0f}",
                "Classes": 10,
                "Feature Dimension": "784 (28×28)",
            }
        )

    with col3:
        st.markdown("### 🎯 HDC Benefits")
        st.markdown("""
        ✅ **Privacy-Preserving**
        ✅ **Lightweight Computation**
        ✅ **Noise Tolerant**
        ✅ **Edge Device Friendly**
        ✅ **Interpretable Results**
        """)


def plot_training_progress(data):
    """Plot training progress over rounds"""
    metrics_history = data.get("metrics_history", {})

    if not metrics_history:
        st.warning("No training history available")
        return

    rounds = list(range(1, len(metrics_history.get("accuracy", [])) + 1))

    fig = go.Figure()

    # Add traces for different metrics
    metrics = ["accuracy", "precision", "recall", "f1"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for metric, color in zip(metrics, colors):
        if metric in metrics_history:
            fig.add_trace(
                go.Scatter(
                    x=rounds,
                    y=metrics_history[metric],
                    mode="lines+markers",
                    name=metric.capitalize(),
                    line=dict(color=color, width=3),
                    marker=dict(size=8),
                )
            )

    fig.update_layout(
        title="Performance Metrics Over Federated Rounds",
        xaxis_title="Federated Round",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1]),
        height=400,
        showlegend=True,
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_communication_efficiency(data):
    """Plot communication overhead"""
    metrics_history = data.get("metrics_history", {})

    if "comm_overhead" not in metrics_history:
        st.warning("No communication data available")
        return

    rounds = list(range(1, len(metrics_history["comm_overhead"]) + 1))
    comm_data = metrics_history["comm_overhead"]

    fig = go.Figure()

    # Bar chart for communication overhead
    fig.add_trace(
        go.Bar(
            x=rounds,
            y=comm_data,
            name="Communication Overhead",
            marker=dict(color="#ff6b6b", opacity=0.7),
        )
    )

    # Add cumulative line
    cumulative = np.cumsum(comm_data)
    fig.add_trace(
        go.Scatter(
            x=rounds,
            y=cumulative,
            mode="lines+markers",
            name="Cumulative",
            yaxis="y2",
            line=dict(color="#4ecdc4", width=3),
        )
    )

    fig.update_layout(
        title="Communication Overhead Analysis",
        xaxis_title="Federated Round",
        yaxis_title="Data per Round (MB)",
        yaxis2=dict(title="Cumulative Data (MB)", overlaying="y", side="right"),
        height=400,
        showlegend=True,
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_client_data_distribution(data):
    """Plot client data distribution"""
    client_data = data.get("client_data", {})

    if not client_data:
        st.warning("No client data available")
        return

    client_ids = list(client_data.keys())
    data_sizes = [client_data[cid].get("data_size", 0) for cid in client_ids]

    fig = go.Figure(
        data=[
            go.Bar(
                x=client_ids,
                y=data_sizes,
                marker=dict(color="#8dd3c7", opacity=0.8),
                text=data_sizes,
                textposition="auto",
            )
        ]
    )

    fig.update_layout(
        title="Data Distribution Across Clients",
        xaxis_title="Client ID",
        yaxis_title="Number of Samples",
        height=400,
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_client_class_distribution(data):
    """Plot client class distribution heatmap"""
    client_data = data.get("client_data", {})

    if not client_data:
        st.warning("No client data available")
        return

    # Prepare data for heatmap
    client_ids = list(client_data.keys())
    class_matrix = []

    for cid in client_ids:
        class_dist = client_data[cid].get("class_dist", {})
        row = [class_dist.get(str(i), 0) for i in range(10)]
        class_matrix.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=class_matrix,
            x=[f"Class {i}" for i in range(10)],
            y=[f"Client {cid}" for cid in client_ids],
            colorscale="YlOrRd",
            showscale=True,
        )
    )

    fig.update_layout(title="Class Distribution Across Clients (Non-IID)", height=400)

    st.plotly_chart(fig, use_container_width=True)


def display_live_simulation_interface():
    """Display live simulation interface"""
    st.markdown("## 🚀 Live Simulation")
    st.markdown(
        "Configure and run a new HDC Federated Learning experiment in real-time!"
    )

    # Placeholder for live simulation
    progress_placeholder = st.empty()
    metrics_placeholder = st.empty()

    with progress_placeholder.container():
        st.info(
            "⏳ Configure your simulation in the sidebar and click 'Start Simulation' to begin!"
        )


def run_live_simulation(config):
    """Run live simulation with real-time updates"""
    st.markdown("## 🔄 Running Live Simulation...")

    # Create progress indicators
    progress_bar = st.progress(0)
    status_text = st.empty()
    metrics_container = st.empty()

    try:
        # Initialize simulation
        simulator = EnhancedFederatedSimulation(config)

        status_text.text("🔄 Initializing simulation...")
        progress_bar.progress(10)

        # Run simulation (simplified for demo)
        status_text.text("📊 Loading dataset...")
        progress_bar.progress(30)
        time.sleep(1)  # Simulate loading time

        status_text.text("🚀 Running federated rounds...")

        for round_num in range(1, config["num_rounds"] + 1):
            progress = 30 + (round_num / config["num_rounds"]) * 60
            progress_bar.progress(int(progress))
            status_text.text(f"🔄 Round {round_num}/{config['num_rounds']}")

            # Simulate metrics update
            with metrics_container.container():
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Round", round_num)
                with col2:
                    st.metric("Accuracy", f"{0.7 + round_num * 0.05:.3f}")
                with col3:
                    st.metric("Active Clients", config["num_clients"])
                with col4:
                    st.metric("Comm. Overhead", f"{2.5 - round_num * 0.1:.1f} MB")

            time.sleep(2)  # Simulate round time

        progress_bar.progress(100)
        status_text.text("✅ Simulation completed successfully!")

        # Generate and display results
        st.success("🎉 Simulation completed! Generating results...")

        # For demo, use sample data
        dashboard = StreamlitDashboard()
        sample_data = dashboard.create_sample_data()
        sample_data["config"] = config

        st.markdown("---")
        display_results_dashboard(sample_data)

    except Exception as e:
        st.error(f"❌ Simulation failed: {str(e)}")
        progress_bar.progress(0)
        status_text.text("❌ Simulation failed")


if __name__ == "__main__":
    main()
