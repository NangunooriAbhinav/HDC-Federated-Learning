# HDC Federated Learning - Implementation Guide

## Quick Start

### 1. Installation
```bash
git clone <repository>
cd mini-proj
pip install -r requirements.txt
```

### 2. Run Demo
```bash
# Quick functionality test
python test_functionality.py

# Full presentation demo
python presentation_demo.py

# Interactive web dashboard
streamlit run web_dashboard.py
```

### 3. Custom Configuration
```python
config = {
    "num_clients": 5,
    "num_rounds": 3,
    "hdc_dimension": 5000,
    "non_iid": True
}
```

## Architecture Components

### Core Modules
- **`hdc.py`**: HDC encoding and operations
- **`client.py`**: Federated client implementation
- **`server.py`**: Aggregation server
- **`evaluate.py`**: Performance evaluation

### Visualization Tools
- **`visualizations.py`**: Comprehensive plotting toolkit
- **`web_dashboard.py`**: Interactive Streamlit dashboard
- **`presentation_demo.py`**: Complete demo orchestrator

## Customization Guide

### Adding New Datasets
1. Implement dataset loader in client initialization
2. Adjust feature dimensions in HDC encoder
3. Update evaluation metrics as needed

### Scaling Parameters
- **HDC Dimension**: Higher = better accuracy, more memory
- **Client Count**: More clients = better generalization
- **Rounds**: More rounds = convergence, longer training

### Performance Tuning
- Use NumPy vectorization for speed
- Implement client sampling for large-scale deployment
- Consider compression for communication optimization

## Deployment Scenarios

### Edge Computing
- Deploy clients on edge devices
- Central server in cloud or fog layer
- Optimize for bandwidth-constrained environments

### Cross-Organizational
- Each organization runs client nodes
- Shared aggregation server
- Privacy-preserving collaboration

### Research Environment
- Simulate various scenarios
- Benchmark against traditional methods
- Generate publication-ready results

## Troubleshooting

### Common Issues
1. **MNIST Download Errors**: Use `run_simulation_safe.py`
2. **Memory Issues**: Reduce HDC dimension
3. **Slow Performance**: Check NumPy installation

### Performance Optimization
- Use appropriate HDC dimensions (1000-10000)
- Batch client updates for efficiency
- Monitor communication overhead

---
*This implementation is designed for research and educational purposes.*
