"""
Unit tests for utility functions.

Tests cover:
- Quantization utilities
- Homography operations
- Visualization tools
- MLflow integration
- General utility functions
"""

import pytest
import torch
import numpy as np
import os
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from utils.quantization import Quantize, quantize_param, quantize_buffer, round_buffer_twd_zero
from utils.homography import HomographyWarping
from utils.visualization import Visualization
from utils.mlflow import log_config, log_results
from utils.utils import (
    load_model, save_model, create_model_dir, save_state_dict,
    batch_to_channel, binary_search_array
)
from utils.iwe import compute_pol_iwe
from utils.gradients import get_grads
from utils.activity_packager import Packager


class TestQuantization:
    """Test quantization utility functions."""
    
    def test_quantize_initialization(self):
        """Test Quantize class initialization."""
        quant = Quantize("weight", -1.0, 1.0, 0.1)
        
        assert quant.name == "weight"
        assert quant.quant_min == -1.0
        assert quant.quant_max == 1.0
        assert quant.step == 0.1
    
    def test_quantize_param(self):
        """Test parameter quantization."""
        # Create a simple module with a parameter
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(10, 10))
        
        module = TestModule()
        original_weight = module.weight.data.clone()
        
        # Apply quantization
        quantize_param(module, "weight", -1.0, 1.0, 0.1)
        
        # Check that parameter is quantized
        assert hasattr(module, "weight_f")  # Full precision parameter
        assert hasattr(module, "weight")    # Quantized parameter
        
        # Check quantization range
        quantized_weight = module.weight
        assert torch.all(quantized_weight >= -1.0)
        assert torch.all(quantized_weight <= 1.0)
        
        # Check that original parameter is preserved
        assert torch.allclose(module.weight_f, original_weight)
    
    def test_quantize_buffer(self):
        """Test buffer quantization."""
        # Create a simple module with a buffer
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.randn(10, 10))
        
        module = TestModule()
        original_weight = module.weight.data.clone()
        
        # Apply quantization
        quantize_buffer(module, "weight", -1.0, 1.0, 0.1)
        
        # Check that buffer is quantized
        assert hasattr(module, "weight_f")  # Full precision buffer
        assert hasattr(module, "weight")    # Quantized buffer
        
        # Check quantization range
        quantized_weight = module.weight
        assert torch.all(quantized_weight >= -1.0)
        assert torch.all(quantized_weight <= 1.0)
    
    def test_round_buffer_twd_zero(self):
        """Test rounding buffer towards zero."""
        # Test with positive values
        x = torch.tensor([1.7, 2.3, 3.8])
        rounded = round_buffer_twd_zero(x, 2)
        expected = torch.tensor([1.0, 2.0, 3.0])
        assert torch.allclose(rounded, expected)
        
        # Test with negative values
        x = torch.tensor([-1.7, -2.3, -3.8])
        rounded = round_buffer_twd_zero(x, 2)
        expected = torch.tensor([-1.0, -2.0, -3.0])
        assert torch.allclose(rounded, expected)
        
        # Test with zero
        x = torch.tensor([0.0])
        rounded = round_buffer_twd_zero(x, 2)
        expected = torch.tensor([0.0])
        assert torch.allclose(rounded, expected)
    
    def test_quantize_compute_quantized(self):
        """Test quantized parameter computation."""
        quant = Quantize("weight", -1.0, 1.0, 0.1)
        
        # Create a mock module
        module = Mock()
        module.weight_f = torch.tensor([0.5, 1.5, -0.7, -1.5])
        
        # Compute quantized values
        quantized = quant.compute_quantized(module)
        
        # Check quantization
        assert torch.all(quantized >= -1.0)
        assert torch.all(quantized <= 1.0)
        
        # Check that values are quantized to step
        for val in quantized:
            assert abs(val - round(val / 0.1) * 0.1) < 1e-6


class TestHomographyWarping:
    """Test homography warping functionality."""
    
    def test_homography_initialization(self, sample_config, device):
        """Test HomographyWarping initialization."""
        homography = HomographyWarping(
            sample_config,
            flow_scaling=sample_config["loss"]["flow_scaling"]
        )
        
        assert homography.flow_scaling == sample_config["loss"]["flow_scaling"]
        assert hasattr(homography, 'K')  # Camera matrix
    
    def test_get_flow_map(self, sample_config, device):
        """Test flow map generation."""
        homography = HomographyWarping(
            sample_config,
            flow_scaling=sample_config["loss"]["flow_scaling"]
        )
        
        # Create sample flow vectors
        flow_vectors = torch.randn(1, 8, 1, 1, device=device)
        
        # Get flow map
        flow_map = homography.get_flow_map(flow_vectors)
        
        # Check output
        assert isinstance(flow_map, list)
        assert len(flow_map) > 0
        assert flow_map[0].shape == (1, 2, 180, 180)
        assert flow_map[0].device == device
    
    def test_pose_to_4ptflow(self, sample_config, device):
        """Test pose to 4-point flow conversion."""
        homography = HomographyWarping(
            sample_config,
            flow_scaling=sample_config["loss"]["flow_scaling"]
        )
        
        # Create sample pose data
        position_OT = torch.randn(1, 3, device=device)
        euler_imu = torch.randn(1, 3, device=device)
        
        # Convert to flow
        flow = homography.pose_to_4ptflow(position_OT, euler_imu)
        
        # Check output
        assert isinstance(flow, list)
        assert len(flow) > 0
        assert flow[0].shape == (1, 2, 180, 180)
        assert flow[0].device == device
    
    def test_reset_pose_gt(self, sample_config, device):
        """Test pose ground truth reset."""
        homography = HomographyWarping(
            sample_config,
            flow_scaling=sample_config["loss"]["flow_scaling"]
        )
        
        # Reset pose ground truth
        homography.reset_pose_gt()
        
        # Should not raise any errors
        assert True


class TestVisualization:
    """Test visualization functionality."""
    
    def test_visualization_initialization(self, sample_config, temp_dir):
        """Test Visualization initialization."""
        vis = Visualization(
            sample_config,
            eval_id="test_eval",
            path_results=temp_dir
        )
        
        assert vis.eval_id == "test_eval"
        assert vis.path_results == temp_dir
    
    def test_visualization_update(self, sample_config, temp_dir, device):
        """Test visualization update functionality."""
        vis = Visualization(
            sample_config,
            eval_id="test_eval",
            path_results=temp_dir
        )
        
        # Create sample data
        inputs = {
            'net_input': torch.randn(1, 2, 180, 180, device=device),
            'event_list': torch.randn(1, 100, 3, device=device),
            'event_mask': torch.ones(1, 180, 180, device=device)
        }
        
        flow_vis = torch.randn(1, 2, 180, 180, device=device)
        iwe = torch.randn(1, 180, 180, device=device)
        
        # Test update (should not raise errors)
        vis.update(inputs, flow_vis, iwe)
        assert True
    
    def test_visualization_store(self, sample_config, temp_dir, device):
        """Test visualization store functionality."""
        vis = Visualization(
            sample_config,
            eval_id="test_eval",
            path_results=temp_dir
        )
        
        # Create sample data
        inputs = {
            'net_input': torch.randn(1, 2, 180, 180, device=device),
            'event_list': torch.randn(1, 100, 3, device=device),
            'event_mask': torch.ones(1, 180, 180, device=device)
        }
        
        flow_vis = torch.randn(1, 2, 180, 180, device=device)
        iwe = torch.randn(1, 180, 180, device=device)
        sequence = "test_sequence"
        
        # Test store (should not raise errors)
        vis.store(inputs, flow_vis, sequence, iwe)
        assert True
    
    def test_visualization_store_ground_truth(self, sample_config, temp_dir, device):
        """Test ground truth storage."""
        vis = Visualization(
            sample_config,
            eval_id="test_eval",
            path_results=temp_dir
        )
        
        # Create sample ground truth
        gt_flow = torch.randn(1, 2, 180, 180, device=device)
        sequence = "test_sequence"
        
        # Test store ground truth (should not raise errors)
        vis.store_ground_truth(gt_flow, sequence)
        assert True


class TestMLflowIntegration:
    """Test MLflow integration utilities."""
    
    def test_log_config(self, sample_config, temp_dir):
        """Test configuration logging."""
        eval_id = log_config(temp_dir, "test_run_id", sample_config)
        
        # Check that eval_id is generated
        assert isinstance(eval_id, str)
        assert len(eval_id) > 0
        
        # Check that config file was created
        config_files = [f for f in os.listdir(temp_dir) if f.endswith('.json')]
        assert len(config_files) > 0
    
    def test_log_results(self, sample_config, temp_dir):
        """Test results logging."""
        # First log config to get eval_id
        eval_id = log_config(temp_dir, "test_run_id", sample_config)
        
        # Create sample results
        results = {
            "AEE": {"sequence1": "0.5", "sequence2": "0.7"},
            "RSAT": {"sequence1": "0.8", "sequence2": "0.9"},
            "Hamming": {"sequence1": "0.6", "sequence2": "0.8"}
        }
        
        # Log results
        log_results("test_run_id", results, temp_dir, eval_id)
        
        # Check that results file was created
        results_files = [f for f in os.listdir(temp_dir) if f.endswith('.json')]
        assert len(results_files) > 0


class TestUtilityFunctions:
    """Test general utility functions."""
    
    def test_load_model(self, sample_config, temp_dir, device):
        """Test model loading functionality."""
        # Create a test model
        from models.model import SpikingRec4ptNet
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Save model
        model_path = os.path.join(temp_dir, "test_model.pth")
        torch.save(model.state_dict(), model_path)
        
        # Load model
        loaded_model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        loaded_model = load_model(model_path, loaded_model, device)
        
        # Check that models have same parameters
        for param1, param2 in zip(model.parameters(), loaded_model.parameters()):
            assert torch.allclose(param1, param2)
    
    def test_save_model(self, sample_config, temp_dir, device):
        """Test model saving functionality."""
        from models.model import SpikingRec4ptNet
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Save model
        model_path = os.path.join(temp_dir, "test_model.pth")
        save_model(model, model_path)
        
        # Check that file was created
        assert os.path.exists(model_path)
        
        # Check that file contains model data
        state_dict = torch.load(model_path, map_location=device)
        assert isinstance(state_dict, dict)
        assert len(state_dict) > 0
    
    def test_create_model_dir(self, temp_dir):
        """Test model directory creation."""
        model_dir = create_model_dir(temp_dir, "test_run_id")
        
        # Check that directory was created
        assert os.path.exists(model_dir)
        assert model_dir.endswith("test_run_id")
    
    def test_save_state_dict(self, sample_config, temp_dir, device):
        """Test state dictionary saving."""
        from models.model import SpikingRec4ptNet
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Save state dict
        state_dict_path = save_state_dict("test_run_id", model)
        
        # Check that file was created
        assert os.path.exists(state_dict_path)
        assert state_dict_path.endswith('.pth')
    
    def test_batch_to_channel(self, device):
        """Test batch to channel conversion."""
        # Create sample batch data
        batch_data = torch.randn(4, 2, 180, 180, device=device)
        
        # Convert to channel format
        channel_data = batch_to_channel(batch_data)
        
        # Check output shape
        assert channel_data.shape == (8, 180, 180)  # 4 * 2 = 8 channels
        assert channel_data.device == device
    
    def test_binary_search_array(self, device):
        """Test binary search array functionality."""
        # Create sorted array
        arr = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], device=device)
        
        # Test search for existing values
        idx = binary_search_array(arr, 0.5)
        assert idx == 4
        
        idx = binary_search_array(arr, 0.1)
        assert idx == 0
        
        idx = binary_search_array(arr, 0.9)
        assert idx == 8
        
        # Test search for non-existing values
        idx = binary_search_array(arr, 0.15)
        assert idx == 1  # Should return index of closest smaller value
        
        idx = binary_search_array(arr, 0.95)
        assert idx == 8  # Should return last index for values larger than max


class TestIWE:
    """Test Image of Warped Events functionality."""
    
    def test_compute_pol_iwe(self, device):
        """Test polarity IWE computation."""
        # Create sample data
        flow_vis = torch.randn(1, 2, 180, 180, device=device)
        event_list = torch.randn(1, 100, 3, device=device)
        resolution = (180, 180)
        event_list_pol_mask_pos = torch.randn(1, 100, 1, device=device)
        event_list_pol_mask_neg = torch.randn(1, 100, 1, device=device)
        
        # Compute IWE
        iwe = compute_pol_iwe(
            flow_vis,
            event_list,
            resolution,
            event_list_pol_mask_pos,
            event_list_pol_mask_neg,
            round_idx=False,
            distortion=False
        )
        
        # Check output
        assert isinstance(iwe, torch.Tensor)
        assert iwe.shape == (1, 180, 180)
        assert iwe.device == device
    
    def test_compute_pol_iwe_with_distortion(self, device):
        """Test polarity IWE computation with distortion."""
        # Create sample data
        flow_vis = torch.randn(1, 2, 180, 180, device=device)
        event_list = torch.randn(1, 100, 3, device=device)
        resolution = (180, 180)
        event_list_pol_mask_pos = torch.randn(1, 100, 1, device=device)
        event_list_pol_mask_neg = torch.randn(1, 100, 1, device=device)
        
        # Compute IWE with distortion
        iwe = compute_pol_iwe(
            flow_vis,
            event_list,
            resolution,
            event_list_pol_mask_pos,
            event_list_pol_mask_neg,
            round_idx=True,
            distortion=True
        )
        
        # Check output
        assert isinstance(iwe, torch.Tensor)
        assert iwe.shape == (1, 180, 180)
        assert iwe.device == device


class TestGradients:
    """Test gradient computation utilities."""
    
    def test_get_grads(self, sample_config, device):
        """Test gradient extraction."""
        from models.model import SpikingRec4ptNet
        
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Create sample input
        input_tensor = torch.randn(1, 2, 180, 180, device=device, requires_grad=True)
        
        # Forward pass
        output = model(input_tensor)
        loss = output['flow_vectors'].sum()
        
        # Backward pass
        loss.backward()
        
        # Get gradients
        grads = get_grads(model.named_parameters())
        
        # Check output
        assert isinstance(grads, list)
        assert len(grads) > 0
        
        for grad_info in grads:
            assert 'name' in grad_info
            assert 'grad' in grad_info
            assert 'norm' in grad_info
            assert isinstance(grad_info['name'], str)
            assert isinstance(grad_info['grad'], torch.Tensor)
            assert isinstance(grad_info['norm'], float)


class TestActivityPackager:
    """Test activity packaging functionality."""
    
    def test_packager_initialization(self, temp_dir):
        """Test Packager initialization."""
        h5_path = os.path.join(temp_dir, "test_activity.h5")
        packager = Packager(h5_path)
        
        assert packager.h5_path == h5_path
    
    def test_package_array(self, temp_dir, device):
        """Test array packaging."""
        h5_path = os.path.join(temp_dir, "test_activity.h5")
        packager = Packager(h5_path)
        
        # Create sample data
        data = torch.randn(1, 32, 45, 45, device=device)
        sample_idx = 0
        dir_name = "layer1"
        
        # Package array
        packager.package_array(data, sample_idx, dir=dir_name)
        
        # Check that file was created
        assert os.path.exists(h5_path)
        
        # Check that data was stored
        import h5py
        with h5py.File(h5_path, 'r') as f:
            assert dir_name in f
            assert str(sample_idx) in f[dir_name]
    
    def test_package_multiple_arrays(self, temp_dir, device):
        """Test packaging multiple arrays."""
        h5_path = os.path.join(temp_dir, "test_activity.h5")
        packager = Packager(h5_path)
        
        # Package multiple arrays
        for i in range(3):
            data = torch.randn(1, 32, 45, 45, device=device)
            packager.package_array(data, i, dir="layer1")
        
        # Check that file was created
        assert os.path.exists(h5_path)
        
        # Check that all data was stored
        import h5py
        with h5py.File(h5_path, 'r') as f:
            assert "layer1" in f
            assert len(f["layer1"]) == 3


class TestUtilityErrorHandling:
    """Test utility function error handling."""
    
    def test_load_model_error_handling(self, temp_dir, device):
        """Test model loading error handling."""
        from models.model import SpikingRec4ptNet
        
        # Test with non-existent file
        non_existent_path = os.path.join(temp_dir, "non_existent.pth")
        
        model = SpikingRec4ptNet(
            kwargs={"name": "SpikingRec4ptNet"},
            crop=16,
            num_bins=2
        ).to(device)
        
        with pytest.raises(FileNotFoundError):
            load_model(non_existent_path, model, device)
    
    def test_save_model_error_handling(self, temp_dir, device):
        """Test model saving error handling."""
        from models.model import SpikingRec4ptNet
        
        model = SpikingRec4ptNet(
            kwargs={"name": "SpikingRec4ptNet"},
            crop=16,
            num_bins=2
        ).to(device)
        
        # Test with invalid path
        invalid_path = "/invalid/path/model.pth"
        
        with pytest.raises((OSError, FileNotFoundError)):
            save_model(model, invalid_path)
    
    def test_binary_search_array_edge_cases(self, device):
        """Test binary search array edge cases."""
        # Test with empty array
        empty_arr = torch.tensor([], device=device)
        idx = binary_search_array(empty_arr, 0.5)
        assert idx == 0
        
        # Test with single element
        single_arr = torch.tensor([0.5], device=device)
        idx = binary_search_array(single_arr, 0.5)
        assert idx == 0
        
        idx = binary_search_array(single_arr, 0.3)
        assert idx == 0
        
        idx = binary_search_array(single_arr, 0.7)
        assert idx == 0
    
    def test_quantization_error_handling(self):
        """Test quantization error handling."""
        # Test with invalid module
        invalid_module = "not_a_module"
        
        with pytest.raises(AttributeError):
            quantize_param(invalid_module, "weight", -1.0, 1.0, 0.1)
        
        # Test with non-existent parameter
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(10, 10))
        
        module = TestModule()
        
        with pytest.raises(AttributeError):
            quantize_param(module, "non_existent_param", -1.0, 1.0, 0.1)
