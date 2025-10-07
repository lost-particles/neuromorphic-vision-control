"""
Pytest configuration and shared fixtures for the test suite.
"""

import os
import sys
import pytest
import torch
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from models.model import *
from models.spiking_submodules import ConvLIF, ConvLoihiLIF, ConvLIFRecurrent
from utils.quantization import quantize_param, quantize_buffer


@pytest.fixture
def project_root_path():
    """Return the project root path."""
    return project_root


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def device():
    """Return the appropriate device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_config():
    """Return a sample configuration for testing."""
    return {
        "data": {
            "path": "data/sr_dataset_gt/sr_dataset_test",
            "mode": "time",
            "window": 0.005,
            "passes_loss": 5,
            "passes_bptt": 5,
            "voxel": None,
            "crop": 16,
            "downsample": 2,
            "bin_max_events": 90,
            "cache": False
        },
        "model": {
            "name": "SpikingRec4ptNet",
            "activations": ["arctanspike", "arctanspike"],
            "final_activation": None,
            "final_bias": True,
            "final_w_scale": 0.01
        },
        "spiking_neuron": {
            "leak_i": [-2.0, 0.1],
            "leak_v": [-2.0, 0.1],
            "thresh": [0.8, 0.1],
            "learn_leak": True,
            "learn_thresh": True,
            "hard_reset": True,
            "delay": False,
            "share_params": True,
            "weights_bits": 6,
            "self_rnn": True
        },
        "loss": {
            "flow_scaling": 32,
            "flow_temp_reg": 0.1,
            "clip_grad": 100.0
        },
        "optimizer": {
            "name": "Adam",
            "lr": 0.0001
        },
        "loader": {
            "n_epochs": 100,
            "batch_size": 1,
            "resolution": [180, 180],
            "augment": ["Horizontal", "Vertical", "Polarity"],
            "augment_prob": [0.5, 0.5, 0.5],
            "gpu": 0
        },
        "distortion": {
            "undistort": True,
            "fx": 208.2445,
            "fy": 208.3810,
            "xc": 90.0,
            "yc": 90.0,
            "dist_coeff": [-0.4344, 0.1873, 0.0, 0.0, 0.0]
        },
        "vis": {
            "verbose": True,
            "enabled": False,
            "px": 400,
            "store_grads": False,
            "ground_truth": False
        }
    }


@pytest.fixture
def sample_event_data():
    """Return sample event camera data for testing."""
    return {
        'x': np.array([50, 100, 150, 200, 75, 125, 175]),
        'y': np.array([30, 80, 130, 180, 55, 105, 155]),
        't': np.array([0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007]),
        'p': np.array([1, -1, 1, -1, 1, -1, 1])
    }


@pytest.fixture
def sample_tensor_data():
    """Return sample tensor data for testing."""
    return {
        'net_input': torch.randn(1, 2, 180, 180),
        'event_list': torch.randn(1, 100, 3),
        'event_mask': torch.ones(1, 180, 180),
        'event_list_pol_mask': torch.randn(1, 100, 2),
        'gt_position_OT': torch.randn(1, 3),
        'gt_Euler_imu': torch.randn(1, 3)
    }


@pytest.fixture
def mock_h5_file(temp_dir):
    """Create a mock H5 file for testing."""
    import h5py
    
    h5_path = os.path.join(temp_dir, "test_data.h5")
    
    with h5py.File(h5_path, 'w') as f:
        # Create event data
        f.create_dataset('events/x', data=np.random.randint(0, 180, 1000))
        f.create_dataset('events/y', data=np.random.randint(0, 180, 1000))
        f.create_dataset('events/t', data=np.random.rand(1000) * 0.1)
        f.create_dataset('events/p', data=np.random.choice([-1, 1], 1000))
        
        # Create ground truth data
        f.create_dataset('gt/position_OT', data=np.random.randn(100, 3))
        f.create_dataset('gt/Euler_imu', data=np.random.randn(100, 3))
        
        # Create camera parameters
        f.attrs['sensor_size'] = [180, 180]
        f.attrs['fx'] = 208.2445
        f.attrs['fy'] = 208.3810
        f.attrs['cx'] = 90.0
        f.attrs['cy'] = 90.0
    
    return h5_path


@pytest.fixture
def sample_model_config():
    """Return a sample model configuration for testing."""
    return {
        "name": "SpikingRec4ptNet",
        "activations": ["arctanspike", "arctanspike"],
        "final_activation": None,
        "final_bias": True,
        "final_w_scale": 0.01,
        "spiking_neuron": {
            "leak_i": [-2.0, 0.1],
            "leak_v": [-2.0, 0.1],
            "thresh": [0.8, 0.1],
            "learn_leak": True,
            "learn_thresh": True,
            "hard_reset": True,
            "delay": False,
            "share_params": True,
            "weights_bits": 6,
            "self_rnn": True
        }
    }


@pytest.fixture
def mock_mlflow_run():
    """Create a mock MLflow run for testing."""
    mock_run = Mock()
    mock_run.data.params = {
        "model/name": "SpikingRec4ptNet",
        "data/path": "data/sr_dataset_gt/sr_dataset_test",
        "loader/batch_size": "1",
        "optimizer/lr": "0.0001"
    }
    mock_run.info.run_id = "test_run_id_12345"
    return mock_run


@pytest.fixture
def sample_flow_vectors():
    """Return sample flow vectors for testing."""
    return torch.randn(1, 8, 1, 1)  # 4-point flow vectors


@pytest.fixture
def sample_spike_data():
    """Return sample spike data for testing."""
    return {
        'spikes': torch.rand(1, 32, 45, 45),  # Sample spike tensor
        'activity': {
            'layer1': torch.rand(1, 16, 90, 90),
            'layer2': torch.rand(1, 32, 45, 45),
            'layer3': torch.rand(1, 64, 23, 23)
        }
    }


@pytest.fixture
def mock_data_loader(sample_config, mock_h5_file):
    """Create a mock data loader for testing."""
    config = sample_config.copy()
    config["data"]["path"] = os.path.dirname(mock_h5_file)
    
    with patch('dataloader.h5.H5Loader') as mock_loader:
        mock_loader.return_value.files = [mock_h5_file]
        mock_loader.return_value.batch_size = 1
        mock_loader.return_value.custom_collate = lambda x: x[0]
        yield mock_loader


@pytest.fixture
def performance_thresholds():
    """Return performance thresholds for testing."""
    return {
        'inference_time_ms': 50.0,  # Maximum inference time in ms
        'memory_usage_mb': 1000.0,  # Maximum memory usage in MB
        'fps_min': 20.0,  # Minimum FPS
        'spike_rate_range': (0.0, 1.0)  # Valid spike rate range
    }


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU"
    )
    config.addinivalue_line(
        "markers", "data: marks tests that require data files"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on test names."""
    for item in items:
        # Add markers based on test file names
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)
        elif "unit" in item.nodeid:
            item.add_marker(pytest.mark.unit)
        
        # Add markers based on test names
        if "gpu" in item.name.lower():
            item.add_marker(pytest.mark.gpu)
        if "data" in item.name.lower():
            item.add_marker(pytest.mark.data)
        if "slow" in item.name.lower() or "benchmark" in item.name.lower():
            item.add_marker(pytest.mark.slow)
