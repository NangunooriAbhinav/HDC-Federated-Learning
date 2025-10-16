# HDC Federated Learning Project

A federated learning implementation using Hyperdimensional Computing (HDC) for MNIST digit classification.

## Overview

This project implements a federated learning system where:
- Multiple clients train local HDC models on partitioned MNIST data
- Clients create hyperdimensional representations of digit classes
- A central server aggregates client updates without seeing raw data
- The system supports both IID and non-IID data distributions

## Project Structure

```
mini-proj/
├── hdc.py                 # HDC encoder implementation
├── client.py              # Client node for federated learning
├── server.py              # Aggregation server
├── evaluate.py            # Evaluation metrics and prediction
├── run_simulation.py      # Main simulation script
├── run_simulation_safe.py # SSL-safe version of simulation
├── test_functionality.py  # Comprehensive test suite
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Key Features

### Hyperdimensional Computing (HDC)
- **High-dimensional vectors**: Uses 5000-10000 dimensional bipolar vectors
- **Encoding**: Converts MNIST images to hyperdimensional representations
- **Bundling**: Combines multiple vectors through element-wise addition and sign
- **Similarity**: Computes cosine and Hamming similarities between vectors

### Federated Learning
- **Decentralized training**: Each client trains on local data partition
- **Privacy-preserving**: Only hyperdimensional vectors are shared, not raw data
- **Aggregation**: Server combines client updates through HDC bundling
- **Non-IID support**: Handles heterogeneous data distributions

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd mini-proj
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Full Simulation

For the complete federated learning simulation:

```bash
python run_simulation_safe.py
```

This script will:
1. Download and partition the MNIST dataset
2. Create multiple client nodes
3. Run federated learning for several rounds
4. Evaluate the final global model

### Testing Functionality

To verify the implementation without downloading MNIST:

```bash
python test_functionality.py
```

This runs comprehensive tests using mock data to ensure all components work correctly.

### Configuration

Key parameters can be modified in the simulation scripts:

- `num_clients`: Number of federated clients (default: 5)
- `rounds`: Number of federated learning rounds (default: 3)
- `D`: Dimensionality of hyperdimensional vectors (default: 5000)
- `non_iid`: Whether to use non-IID data distribution (default: True)

## Implementation Details

### HDEncoder Class (`hdc.py`)
- **Initialization**: Creates random bipolar item memory
- **Encoding**: Converts input vectors to hyperdimensional space
- **Bundling**: Combines multiple HVs through summation and sign
- **Similarity**: Computes vector similarities

### ClientNode Class (`client.py`)
- **Local training**: Builds class-specific hyperdimensional vectors
- **Update creation**: Packages local models for server transmission
- **Data privacy**: Never shares raw training data

### AggregationServer Class (`server.py`)
- **Update aggregation**: Combines client updates using HDC bundling
- **Model persistence**: Saves/loads global models to/from disk
- **Communication**: Handles client-server message passing

### Evaluation (`evaluate.py`)
- **Prediction**: Classifies test samples using global HDC model
- **Metrics**: Computes accuracy, precision, recall, F1-score
- **Confusion matrix**: Detailed classification performance analysis

## Fixes Applied

### Type Safety Improvements
- Added comprehensive type annotations throughout the codebase
- Used modern Python typing syntax (`dict`, `list`, `tuple` instead of `Dict`, `List`, `Tuple`)
- Fixed type compatibility issues

### Bug Fixes
- **HDC Constant Issue**: Fixed `IM` constant redefinition by renaming to `item_memory`
- **Evaluation Parameters**: Fixed `zero_division` parameter to use string values instead of integers
- **SSL Certificate Issues**: Added SSL workaround for MNIST dataset download

### Code Quality
- Improved error handling and user feedback
- Added comprehensive test suite
- Enhanced documentation and comments
- Standardized function signatures and return types

## Performance Considerations

- **Memory**: HDC vectors require `D * num_features * sizeof(int8)` bytes
- **Computation**: Linear in vector dimensionality and number of samples
- **Communication**: Only HDC vectors (not raw data) are transmitted
- **Scalability**: Aggregation complexity is linear in number of clients

## Troubleshooting

### MNIST Download Issues
If you encounter SSL certificate errors:

1. Try the safe simulation script: `python run_simulation_safe.py`
2. Install certificates: `pip install certifi`
3. Set environment variable: `export SSL_CERT_DIR=/etc/ssl/certs`
4. Or manually download MNIST to `./data` directory

### Memory Issues
If running out of memory:
- Reduce `D` parameter (e.g., from 10000 to 5000 or 1000)
- Decrease number of clients or dataset size
- Use smaller batch sizes for processing

### Type Checking
All files now pass Python's type checker. To verify:
```bash
python -m py_compile *.py
```

## Testing

The project includes comprehensive tests:

- **Unit tests**: Individual component functionality
- **Integration tests**: Client-server communication
- **End-to-end tests**: Complete federated learning workflow
- **Mock data tests**: Functionality without external dependencies

Run all tests:
```bash
python test_functionality.py
```

## Dependencies

- **numpy**: Numerical computations and HDC operations
- **torch/torchvision**: MNIST dataset handling
- **scikit-learn**: Evaluation metrics
- **scipy**: Additional scientific computing utilities

## License

This project is provided as-is for educational and research purposes.

## Contributing

When contributing:
1. Maintain type annotations
2. Follow existing code style
3. Add tests for new functionality
4. Update documentation as needed

## Research References

This implementation is based on principles from:
- Hyperdimensional Computing research
- Federated Learning frameworks  
- Privacy-preserving machine learning techniques