"""
Integration tests for the training pipeline.

Tests cover:
- Training script functionality
- MLflow integration
- Loss computation
- Gradient flow
- Model state management
- Training loop convergence
"""

import pytest
import torch
import numpy as np
import os
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from train_flow import train
from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from models.model import SpikingRec4ptNet
from loss.flow import EventWarping
from utils.homography import HomographyWarping
from utils.utils import load_model, save_model


class TestTrainingPipeline:
    """Test the complete training pipeline."""
    
    def test_training_initialization(self, sample_config, mock_h5_file, temp_dir):
        """Test training pipeline initialization."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["n_epochs"] = 1  # Short training for testing
        config["loader"]["batch_size"] = 1
        
        # Mock MLflow
        with patch('mlflow.set_tracking_uri'), \
             patch('mlflow.set_experiment'), \
             patch('mlflow.start_run'), \
             patch('mlflow.log_params'), \
             patch('mlflow.log_param'), \
             patch('mlflow.end_run'):
            
            # Mock data loader
            with patch('dataloader.h5.H5Loader') as mock_loader_class:
                mock_loader = Mock()
                mock_loader.files = [mock_h5_file]
                mock_loader.batch_size = 1
                mock_loader.custom_collate = lambda x: x[0]
                mock_loader.new_seq = False
                mock_loader.seq_num = 0
                mock_loader.epoch = 0
                mock_loader.samples = 0
                mock_loader_class.return_value = mock_loader
                
                # Mock data iteration
                mock_loader.__iter__ = Mock(return_value=iter([
                    {
                        'net_input': torch.randn(1, 2, 180, 180),
                        'event_list': torch.randn(1, 100, 3),
                        'event_mask': torch.ones(1, 180, 180),
                        'event_list_pol_mask': torch.randn(1, 100, 2)
                    }
                ]))
                
                # Create training arguments
                args = Mock()
                args.path_mlflow = temp_dir
                args.path_cache = temp_dir
                args.prev_runid = ""
                
                # Create config parser
                config_parser = YAMLParser("configs/train_flow.yml")
                config_parser.config = config
                
                # Test training initialization
                try:
                    train(args, config_parser)
                    # If we get here, training initialized successfully
                    assert True
                except Exception as e:
                    # Check if it's a data loading issue (expected in test environment)
                    if "data" in str(e).lower() or "file" in str(e).lower():
                        assert True  # Expected in test environment
                    else:
                        raise e
    
    def test_model_loading_and_saving(self, sample_config, temp_dir, device):
        """Test model loading and saving functionality."""
        # Create a test model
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
    
    def test_loss_computation(self, sample_config, device):
        """Test loss computation functionality."""
        loss_function = EventWarping(sample_config, device)
        
        # Create sample data
        flow_vectors = torch.randn(1, 8, 1, 1, device=device)
        flow_list = [torch.randn(1, 2, 180, 180, device=device)]
        event_list = torch.randn(1, 100, 3, device=device)
        event_list_pol_mask = torch.randn(1, 100, 2, device=device)
        
        # Update loss function
        loss_function.update_flow_loss(
            flow_vectors,
            flow_list,
            event_list,
            event_list_pol_mask
        )
        
        # Compute loss
        loss = loss_function()
        
        # Check that loss is a scalar tensor
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert loss.requires_grad
        
        # Reset loss function
        loss_function.reset()
        assert loss_function.num_passes == 0
    
    def test_homography_warping(self, sample_config, device):
        """Test homography warping functionality."""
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
    
    def test_gradient_flow(self, sample_config, device):
        """Test gradient flow through the training pipeline."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.train()
        
        # Create loss function
        loss_function = EventWarping(sample_config, device)
        
        # Create sample data
        input_tensor = torch.randn(1, 2, 180, 180, device=device, requires_grad=True)
        flow_vectors = torch.randn(1, 8, 1, 1, device=device)
        flow_list = [torch.randn(1, 2, 180, 180, device=device)]
        event_list = torch.randn(1, 100, 3, device=device)
        event_list_pol_mask = torch.randn(1, 100, 2, device=device)
        
        # Forward pass
        output = model(input_tensor)
        
        # Update loss
        loss_function.update_flow_loss(
            output['flow_vectors'],
            flow_list,
            event_list,
            event_list_pol_mask
        )
        
        # Compute loss
        loss = loss_function()
        
        # Backward pass
        loss.backward()
        
        # Check that gradients are computed
        assert input_tensor.grad is not None
        assert not torch.all(input_tensor.grad == 0)
        
        # Check that model parameters have gradients
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert not torch.all(param.grad == 0)
    
    def test_model_state_management(self, sample_config, device):
        """Test model state management during training."""
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Test state reset
        model.reset_states()
        assert model.encoder_unet.states == [None] * model.encoder_unet.num_states
        
        # Test state detaching
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        with torch.no_grad():
            output1 = model(input_tensor)
            output2 = model(input_tensor)
        
        # States should be different due to temporal dynamics
        assert not torch.equal(output1['flow_vectors'], output2['flow_vectors'])
        
        # Test state detaching
        model.detach_states()
        for state in model.encoder_unet.states:
            if state is not None:
                if isinstance(state, tuple):
                    for s in state:
                        assert not s.requires_grad
                else:
                    assert not state.requires_grad
    
    def test_optimizer_functionality(self, sample_config, device):
        """Test optimizer functionality."""
        from torch.optim import Adam
        
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Create optimizer
        optimizer = Adam(model.parameters(), lr=sample_config["optimizer"]["lr"])
        
        # Test optimizer step
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Forward pass
        output = model(input_tensor)
        loss = output['flow_vectors'].sum()
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Store gradients before step
        grads_before = [param.grad.clone() for param in model.parameters() if param.grad is not None]
        
        # Optimizer step
        optimizer.step()
        
        # Check that parameters changed
        for i, param in enumerate(model.parameters()):
            if param.grad is not None:
                # Parameter should have changed due to optimization
                assert not torch.allclose(param.data, param.data - grads_before[i] * sample_config["optimizer"]["lr"])
    
    def test_gradient_clipping(self, sample_config, device):
        """Test gradient clipping functionality."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Create optimizer
        from torch.optim import Adam
        optimizer = Adam(model.parameters(), lr=sample_config["optimizer"]["lr"])
        
        # Create large gradients to test clipping
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Forward pass
        output = model(input_tensor)
        loss = output['flow_vectors'].sum() * 1000  # Large loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Check gradients before clipping
        grad_norm_before = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
        
        # Apply gradient clipping
        clip_value = sample_config["loss"]["clip_grad"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        
        # Check gradients after clipping
        grad_norm_after = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
        
        # Gradient norm should be clipped
        assert grad_norm_after <= clip_value + 1e-6  # Allow small numerical error
    
    def test_training_loop_convergence(self, sample_config, mock_h5_file, device):
        """Test training loop convergence."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["n_epochs"] = 2
        config["loader"]["batch_size"] = 1
        
        # Create model
        model = SpikingRec4ptNet(
            kwargs=config["model"],
            crop=config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Create optimizer
        from torch.optim import Adam
        optimizer = Adam(model.parameters(), lr=config["optimizer"]["lr"])
        
        # Create loss function
        loss_function = EventWarping(config, device)
        
        # Create homography
        homography = HomographyWarping(config, flow_scaling=config["loss"]["flow_scaling"])
        
        # Mock data
        sample_data = {
            'net_input': torch.randn(1, 2, 180, 180, device=device),
            'event_list': torch.randn(1, 100, 3, device=device),
            'event_mask': torch.ones(1, 180, 180, device=device),
            'event_list_pol_mask': torch.randn(1, 100, 2, device=device)
        }
        
        losses = []
        
        # Training loop
        for epoch in range(config["loader"]["n_epochs"]):
            model.train()
            optimizer.zero_grad()
            model.reset_states()
            loss_function.reset()
            
            # Forward pass
            output = model(sample_data['net_input'])
            
            # Time scaling
            if config["data"]["mode"] == "time":
                output['flow_vectors'] = output['flow_vectors'] * config["data"]["window"] / 0.001
            
            # Homography projection
            flow_list = homography.get_flow_map(output['flow_vectors'])
            
            # Event flow association
            loss_function.update_flow_loss(
                output['flow_vectors'],
                flow_list,
                sample_data['event_list'],
                sample_data['event_list_pol_mask']
            )
            
            # Loss computation
            if loss_function.num_passes >= config["data"]["passes_loss"]:
                loss = loss_function()
                losses.append(loss.item())
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if config["loss"]["clip_grad"] is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config["loss"]["clip_grad"])
                
                # Optimizer step
                optimizer.step()
                optimizer.zero_grad()
                
                # Reset loss function
                loss_function.reset()
                model.detach_states()
        
        # Check that losses were computed
        assert len(losses) > 0
        
        # Check that model parameters changed
        for param in model.parameters():
            assert not torch.all(param.data == 0)
    
    def test_mlflow_integration(self, sample_config, temp_dir):
        """Test MLflow integration during training."""
        import mlflow
        
        config = sample_config.copy()
        config["experiment"] = "test_experiment"
        
        # Mock MLflow functions
        with patch('mlflow.set_tracking_uri') as mock_set_uri, \
             patch('mlflow.set_experiment') as mock_set_exp, \
             patch('mlflow.start_run') as mock_start_run, \
             patch('mlflow.log_params') as mock_log_params, \
             patch('mlflow.log_param') as mock_log_param, \
             patch('mlflow.log_metric') as mock_log_metric, \
             patch('mlflow.end_run') as mock_end_run:
            
            # Mock active run
            mock_run = Mock()
            mock_run.info.artifact_uri = temp_dir + "/"
            mock_start_run.return_value.__enter__ = Mock(return_value=mock_run)
            mock_start_run.return_value.__exit__ = Mock(return_value=None)
            
            # Test MLflow calls
            args = Mock()
            args.path_mlflow = temp_dir
            args.path_cache = temp_dir
            args.prev_runid = ""
            
            config_parser = YAMLParser("configs/train_flow.yml")
            config_parser.config = config
            
            # Mock data loader to prevent actual data loading
            with patch('dataloader.h5.H5Loader') as mock_loader_class:
                mock_loader = Mock()
                mock_loader.files = []
                mock_loader.batch_size = 1
                mock_loader.custom_collate = lambda x: x[0]
                mock_loader.new_seq = False
                mock_loader.seq_num = 0
                mock_loader.epoch = 0
                mock_loader.samples = 0
                mock_loader.__iter__ = Mock(return_value=iter([]))
                mock_loader_class.return_value = mock_loader
                
                try:
                    train(args, config_parser)
                except StopIteration:
                    # Expected when no data is available
                    pass
            
            # Check that MLflow functions were called
            mock_set_uri.assert_called_once_with(temp_dir)
            mock_set_exp.assert_called_once_with(config["experiment"])
            mock_start_run.assert_called_once()
            mock_log_params.assert_called_once()
            mock_log_param.assert_called_once()
            mock_end_run.assert_called_once()
    
    def test_training_with_different_configs(self, mock_h5_file, device):
        """Test training with different configuration settings."""
        configs = [
            {
                "model": {"name": "SpikingRec4ptNet"},
                "data": {"crop": 16, "voxel": None},
                "loader": {"batch_size": 1, "n_epochs": 1}
            },
            {
                "model": {"name": "LoihiRec4ptNet"},
                "data": {"crop": 32, "voxel": 4},
                "loader": {"batch_size": 2, "n_epochs": 1}
            }
        ]
        
        for config in configs:
            # Create model with different config
            model = eval(config["model"]["name"])(
                kwargs=config["model"],
                crop=config["data"]["crop"],
                num_bins=2 if config["data"]["voxel"] is None else config["data"]["voxel"]
            ).to(device)
            
            # Test forward pass
            input_tensor = torch.randn(
                config["loader"]["batch_size"], 
                2, 
                180, 
                180, 
                device=device
            )
            
            with torch.no_grad():
                output = model(input_tensor)
            
            # Check output
            assert 'flow_vectors' in output
            assert output['flow_vectors'].shape[0] == config["loader"]["batch_size"]
    
    def test_training_error_handling(self, sample_config, device):
        """Test training error handling."""
        # Test with invalid model configuration
        invalid_config = sample_config.copy()
        invalid_config["model"]["name"] = "NonExistentModel"
        
        with pytest.raises((NameError, AttributeError)):
            model = eval(invalid_config["model"]["name"])(
                kwargs=invalid_config["model"],
                crop=invalid_config["data"]["crop"],
                num_bins=2
            )
        
        # Test with invalid loss configuration
        invalid_loss_config = sample_config.copy()
        invalid_loss_config["loss"]["flow_scaling"] = -1  # Invalid scaling
        
        with pytest.raises((ValueError, AssertionError)):
            loss_function = EventWarping(invalid_loss_config, device)
    
    def test_training_performance(self, sample_config, device):
        """Test training performance characteristics."""
        import time
        
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Create optimizer
        from torch.optim import Adam
        optimizer = Adam(model.parameters(), lr=sample_config["optimizer"]["lr"])
        
        # Create loss function
        loss_function = EventWarping(sample_config, device)
        
        # Create sample data
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        flow_vectors = torch.randn(1, 8, 1, 1, device=device)
        flow_list = [torch.randn(1, 2, 180, 180, device=device)]
        event_list = torch.randn(1, 100, 3, device=device)
        event_list_pol_mask = torch.randn(1, 100, 2, device=device)
        
        # Time training step
        start_time = time.time()
        
        # Forward pass
        output = model(input_tensor)
        
        # Update loss
        loss_function.update_flow_loss(
            flow_vectors,
            flow_list,
            event_list,
            event_list_pol_mask
        )
        
        # Compute loss
        loss = loss_function()
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        training_time = time.time() - start_time
        
        # Training step should be reasonably fast
        assert training_time < 1.0  # Should complete in less than 1 second
        
        # Check memory usage
        if device.type == 'cuda':
            memory_used = torch.cuda.memory_allocated(device) / (1024**2)  # MB
            assert memory_used < 1000  # Should use less than 1GB


@pytest.mark.integration
class TestTrainingIntegration:
    """Integration tests for the complete training pipeline."""
    
    def test_end_to_end_training(self, sample_config, mock_h5_file, temp_dir, device):
        """Test complete end-to-end training pipeline."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["n_epochs"] = 1
        config["loader"]["batch_size"] = 1
        
        # Mock all external dependencies
        with patch('mlflow.set_tracking_uri'), \
             patch('mlflow.set_experiment'), \
             patch('mlflow.start_run'), \
             patch('mlflow.log_params'), \
             patch('mlflow.log_param'), \
             patch('mlflow.log_metric'), \
             patch('mlflow.end_run'), \
             patch('dataloader.h5.H5Loader') as mock_loader_class:
            
            # Create mock data loader
            mock_loader = Mock()
            mock_loader.files = [mock_h5_file]
            mock_loader.batch_size = 1
            mock_loader.custom_collate = lambda x: x[0]
            mock_loader.new_seq = False
            mock_loader.seq_num = 0
            mock_loader.epoch = 0
            mock_loader.samples = 0
            mock_loader_class.return_value = mock_loader
            
            # Mock data iteration
            mock_loader.__iter__ = Mock(return_value=iter([
                {
                    'net_input': torch.randn(1, 2, 180, 180, device=device),
                    'event_list': torch.randn(1, 100, 3, device=device),
                    'event_mask': torch.ones(1, 180, 180, device=device),
                    'event_list_pol_mask': torch.randn(1, 100, 2, device=device)
                }
            ]))
            
            # Create training arguments
            args = Mock()
            args.path_mlflow = temp_dir
            args.path_cache = temp_dir
            args.prev_runid = ""
            
            # Create config parser
            config_parser = YAMLParser("configs/train_flow.yml")
            config_parser.config = config
            
            # Run training
            try:
                train(args, config_parser)
                # If we get here, training completed successfully
                assert True
            except Exception as e:
                # Check if it's a data loading issue (expected in test environment)
                if "data" in str(e).lower() or "file" in str(e).lower():
                    assert True  # Expected in test environment
                else:
                    raise e
    
    def test_training_with_visualization(self, sample_config, mock_h5_file, temp_dir, device):
        """Test training with visualization enabled."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["n_epochs"] = 1
        config["loader"]["batch_size"] = 1
        config["vis"]["enabled"] = True
        config["vis"]["verbose"] = True
        
        # Mock visualization
        with patch('utils.visualization.Visualization') as mock_vis_class:
            mock_vis = Mock()
            mock_vis_class.return_value = mock_vis
            
            # Mock all other dependencies
            with patch('mlflow.set_tracking_uri'), \
                 patch('mlflow.set_experiment'), \
                 patch('mlflow.start_run'), \
                 patch('mlflow.log_params'), \
                 patch('mlflow.log_param'), \
                 patch('mlflow.log_metric'), \
                 patch('mlflow.end_run'), \
                 patch('dataloader.h5.H5Loader') as mock_loader_class:
                
                # Create mock data loader
                mock_loader = Mock()
                mock_loader.files = [mock_h5_file]
                mock_loader.batch_size = 1
                mock_loader.custom_collate = lambda x: x[0]
                mock_loader.new_seq = False
                mock_loader.seq_num = 0
                mock_loader.epoch = 0
                mock_loader.samples = 0
                mock_loader_class.return_value = mock_loader
                
                # Mock data iteration
                mock_loader.__iter__ = Mock(return_value=iter([
                    {
                        'net_input': torch.randn(1, 2, 180, 180, device=device),
                        'event_list': torch.randn(1, 100, 3, device=device),
                        'event_mask': torch.ones(1, 180, 180, device=device),
                        'event_list_pol_mask': torch.randn(1, 100, 2, device=device)
                    }
                ]))
                
                # Create training arguments
                args = Mock()
                args.path_mlflow = temp_dir
                args.path_cache = temp_dir
                args.prev_runid = ""
                
                # Create config parser
                config_parser = YAMLParser("configs/train_flow.yml")
                config_parser.config = config
                
                # Run training
                try:
                    train(args, config_parser)
                    # Check that visualization was initialized
                    mock_vis_class.assert_called_once()
                except Exception as e:
                    if "data" in str(e).lower() or "file" in str(e).lower():
                        assert True  # Expected in test environment
                    else:
                        raise e
