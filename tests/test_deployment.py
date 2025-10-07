"""
Tests for real-time deployment and hardware deployment functionality.

Tests cover:
- Real-time inference engine
- Hardware-specific deployment
- Performance benchmarking
- Event source simulation
- Deployment package creation
"""

import pytest
import torch
import numpy as np
import os
import tempfile
import shutil
import time
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from scripts.deploy_realtime import RealTimeInference, EventSource, H5EventSource, SimulatedEventSource
from scripts.deploy_hardware import HardwareDeployment
from scripts.benchmark_performance import PerformanceBenchmark
from scripts.test_realtime import test_realtime_inference, test_hardware_deployment


class TestRealTimeInference:
    """Test real-time inference engine functionality."""
    
    def test_realtime_inference_initialization(self, mock_mlflow_run, device):
        """Test RealTimeInference initialization."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            engine = RealTimeInference(
                run_id="test_run_id_12345",
                target_fps=30
            )
            
            assert engine.run_id == "test_run_id_12345"
            assert engine.target_fps == 30
            assert engine.frame_time == 1.0 / 30
            assert engine.device == device
            assert engine.is_running == False
    
    def test_model_loading(self, mock_mlflow_run, sample_config, device):
        """Test model loading in real-time inference."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run), \
             patch('utils.utils.load_model') as mock_load_model:
            
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_load_model.return_value = mock_model
            
            engine = RealTimeInference(
                run_id="test_run_id_12345",
                target_fps=30
            )
            
            # Check that model was loaded
            mock_load_model.assert_called_once()
            assert engine.model == mock_model
    
    def test_event_preprocessing(self, mock_mlflow_run, sample_event_data, device):
        """Test event preprocessing functionality."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            engine = RealTimeInference(
                run_id="test_run_id_12345",
                target_fps=30
            )
            
            # Test with dict event data
            processed = engine.preprocess_events(sample_event_data)
            assert processed is not None
            assert processed.shape[0] == 1  # Batch dimension
            assert processed.shape[1] == 2  # Polarity channels
            
            # Test with tensor data
            tensor_data = torch.randn(1, 2, 180, 180, device=device)
            processed = engine.preprocess_events(tensor_data)
            assert torch.equal(processed, tensor_data)
            
            # Test with None data
            processed = engine.preprocess_events(None)
            assert processed is None
    
    def test_inference_step(self, mock_mlflow_run, sample_event_data, device):
        """Test single inference step."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_output = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device),
                'spikes': torch.rand(1, 32, 45, 45, device=device)
            }
            mock_model.return_value = mock_output
            
            with patch('utils.utils.load_model', return_value=mock_model):
                engine = RealTimeInference(
                    run_id="test_run_id_12345",
                    target_fps=30
                )
                engine.model = mock_model
                
                # Test inference step
                output = engine.inference_step(sample_event_data)
                
                # Check output
                assert output is not None
                assert 'flow_vectors' in output
                assert 'spikes' in output
                
                # Check performance tracking
                assert engine.performance_stats['frame_count'] == 1
                assert len(engine.performance_stats['inference_times']) == 1
                assert len(engine.performance_stats['spike_rates']) == 1
    
    def test_flow_processing(self, mock_mlflow_run, device):
        """Test flow output processing."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            engine = RealTimeInference(
                run_id="test_run_id_12345",
                target_fps=30
            )
            
            # Mock homography
            mock_homography = Mock()
            mock_homography.get_flow_map.return_value = [torch.randn(1, 2, 180, 180, device=device)]
            engine.homography = mock_homography
            
            # Test flow processing
            model_output = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device)
            }
            
            flow_map = engine.process_flow_output(model_output)
            
            # Check output
            assert flow_map is not None
            assert flow_map.shape == (1, 2, 180, 180)
            assert flow_map.device == device
    
    def test_performance_stats(self, mock_mlflow_run, device):
        """Test performance statistics tracking."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            engine = RealTimeInference(
                run_id="test_run_id_12345",
                target_fps=30
            )
            
            # Simulate some inference steps
            engine.performance_stats['frame_count'] = 10
            engine.performance_stats['inference_times'] = [0.01, 0.02, 0.015, 0.018, 0.012]
            engine.performance_stats['spike_rates'] = [0.1, 0.2, 0.15, 0.18, 0.12]
            engine.performance_stats['total_time'] = 0.1
            
            stats = engine.get_performance_stats()
            
            # Check stats
            assert stats['frame_count'] == 10
            assert stats['current_fps'] > 0
            assert stats['target_fps'] == 30
            assert stats['fps_efficiency'] > 0
            assert stats['avg_spike_rate'] > 0
    
    def test_model_state_reset(self, mock_mlflow_run, device):
        """Test model state reset functionality."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            # Mock model with reset_states method
            mock_model = Mock()
            mock_model.reset_states.return_value = None
            
            with patch('utils.utils.load_model', return_value=mock_model):
                engine = RealTimeInference(
                    run_id="test_run_id_12345",
                    target_fps=30
                )
                engine.model = mock_model
                
                # Test state reset
                engine.reset_model_states()
                mock_model.reset_states.assert_called_once()
    
    def test_realtime_loop_control(self, mock_mlflow_run, device):
        """Test real-time loop control functionality."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            engine = RealTimeInference(
                run_id="test_run_id_12345",
                target_fps=30
            )
            
            # Test loop control
            assert engine.is_running == False
            
            engine.is_running = True
            assert engine.is_running == True
            
            engine.is_running = False
            assert engine.is_running == False


class TestEventSource:
    """Test event source implementations."""
    
    def test_base_event_source(self):
        """Test base EventSource class."""
        source = EventSource()
        
        # Should return None by default
        events = source.get_events()
        assert events is None
    
    def test_simulated_event_source(self):
        """Test SimulatedEventSource functionality."""
        source = SimulatedEventSource(
            sensor_size=(180, 240),
            event_rate=1000
        )
        
        assert source.sensor_size == (180, 240)
        assert source.event_rate == 1000
        assert source.time == 0.0
        
        # Test event generation
        events = source.get_events()
        
        assert events is not None
        assert 'x' in events
        assert 'y' in events
        assert 't' in events
        assert 'p' in events
        
        # Check event properties
        assert len(events['x']) == len(events['y'])
        assert len(events['y']) == len(events['t'])
        assert len(events['t']) == len(events['p'])
        
        # Check coordinate bounds
        assert np.all(events['x'] >= 0)
        assert np.all(events['x'] < 240)
        assert np.all(events['y'] >= 0)
        assert np.all(events['y'] < 180)
        
        # Check polarity values
        assert np.all(np.isin(events['p'], [-1, 1]))
        
        # Check time progression
        initial_time = source.time
        source.get_events()
        assert source.time > initial_time
    
    def test_h5_event_source(self, sample_config, mock_h5_file, device):
        """Test H5EventSource functionality."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        
        with patch('dataloader.h5.H5Loader') as mock_loader_class:
            mock_loader = Mock()
            mock_loader.batch_size = 1
            mock_loader.custom_collate = lambda x: x[0]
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
            
            source = H5EventSource(mock_h5_file, config)
            
            # Test event retrieval
            events = source.get_events()
            assert events is not None
            assert 'net_input' in events
            
            # Test iteration end
            events = source.get_events()
            assert events is None


class TestHardwareDeployment:
    """Test hardware-specific deployment functionality."""
    
    def test_hardware_deployment_initialization(self, mock_mlflow_run):
        """Test HardwareDeployment initialization."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="auto"
            )
            
            assert deployment.run_id == "test_run_id_12345"
            assert deployment.target_hardware in ["cpu", "gpu", "jetson_nano"]
    
    def test_hardware_detection(self):
        """Test hardware auto-detection."""
        # Test CPU detection
        with patch('torch.cuda.is_available', return_value=False):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="auto"
            )
            assert deployment.target_hardware == "cpu"
        
        # Test GPU detection
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.get_device_name', return_value="NVIDIA GeForce RTX 3080"):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="auto"
            )
            assert deployment.target_hardware == "gpu"
        
        # Test Jetson Nano detection
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.get_device_name', return_value="NVIDIA Jetson Nano"):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="auto"
            )
            assert deployment.target_hardware == "jetson_nano"
    
    def test_cpu_deployment(self, mock_mlflow_run, sample_config, device, temp_dir):
        """Test CPU deployment functionality."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="cpu"
            )
            
            # Mock model loading
            mock_model = Mock()
            mock_model.state_dict.return_value = {}
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = None
            
            with patch('utils.utils.load_model', return_value=mock_model), \
                 patch('torch.save') as mock_save:
                
                package = deployment.deploy_for_cpu()
                
                # Check package structure
                assert 'model' in package
                assert 'config' in package
                assert 'optimizations' in package
                assert 'target_hardware' in package
                assert package['target_hardware'] == 'cpu'
                
                # Check optimizations
                optimizations = package['optimizations']
                assert 'quantization' in optimizations
                assert 'batch_size' in optimizations
                assert 'max_fps' in optimizations
                assert 'memory_optimization' in optimizations
                assert 'cpu_optimization' in optimizations
    
    def test_gpu_deployment(self, mock_mlflow_run, sample_config, device, temp_dir):
        """Test GPU deployment functionality."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="gpu"
            )
            
            # Mock model loading
            mock_model = Mock()
            mock_model.state_dict.return_value = {}
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = None
            
            with patch('utils.utils.load_model', return_value=mock_model), \
                 patch('torch.save') as mock_save:
                
                package = deployment.deploy_for_gpu()
                
                # Check package structure
                assert 'model' in package
                assert 'config' in package
                assert 'optimizations' in package
                assert 'target_hardware' in package
                assert package['target_hardware'] == 'gpu'
                
                # Check optimizations
                optimizations = package['optimizations']
                assert 'mixed_precision' in optimizations
                assert 'batch_size' in optimizations
                assert 'max_fps' in optimizations
                assert 'memory_optimization' in optimizations
                assert 'tensorrt_ready' in optimizations
    
    def test_loihi_deployment(self, mock_mlflow_run, sample_config, device, temp_dir):
        """Test Loihi deployment functionality."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="loihi"
            )
            
            # Mock model loading
            mock_model = Mock()
            mock_model.named_parameters.return_value = [
                ('encoder.0.weight', torch.randn(32, 2, 3, 3)),
                ('encoder.0.thresh', torch.randn(32, 1, 1)),
                ('encoder.0.leak_i', torch.randn(32, 1, 1)),
                ('encoder.0.leak_v', torch.randn(32, 1, 1))
            ]
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = None
            
            with patch('utils.utils.load_model', return_value=mock_model), \
                 patch('torch.save') as mock_save:
                
                package = deployment.deploy_for_loihi()
                
                # Check package structure
                assert 'loihi_parameters' in package
                assert 'config' in package
                assert 'optimizations' in package
                assert 'target_hardware' in package
                assert package['target_hardware'] == 'loihi'
                
                # Check Loihi parameters
                loihi_params = package['loihi_parameters']
                assert len(loihi_params) > 0
                
                for param_name, param_data in loihi_params.items():
                    assert 'data' in param_data
                    assert 'bits' in param_data
                    assert 'range' in param_data
    
    def test_deployment_script_creation(self, mock_mlflow_run, temp_dir):
        """Test deployment script creation."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="cpu"
            )
            
            # Test script creation
            script_path = deployment.create_deployment_script("cpu")
            
            # Check that script was created
            assert script_path is not None
            assert os.path.exists(script_path)
            
            # Check script content
            with open(script_path, 'r') as f:
                content = f.read()
                assert "deploy_on_cpu" in content
                assert "Neuromorphic Vision-to-Control" in content


class TestPerformanceBenchmark:
    """Test performance benchmarking functionality."""
    
    def test_benchmark_initialization(self, mock_mlflow_run):
        """Test PerformanceBenchmark initialization."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            assert benchmark.run_id == "test_run_id_12345"
            assert 'hardware_info' in benchmark.results
            assert 'benchmarks' in benchmark.results
    
    def test_hardware_info_collection(self, mock_mlflow_run):
        """Test hardware information collection."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            hardware_info = benchmark.results['hardware_info']
            
            # Check hardware info structure
            assert 'cpu' in hardware_info
            assert 'memory' in hardware_info
            assert 'platform' in hardware_info
            assert 'python_version' in hardware_info
            assert 'gpu' in hardware_info
    
    def test_inference_speed_benchmark(self, mock_mlflow_run, device):
        """Test inference speed benchmarking."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_model.return_value = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device)
            }
            
            with patch('utils.utils.load_model', return_value=mock_model):
                stats = benchmark.benchmark_inference_speed(num_iterations=10, warmup=2)
                
                # Check stats structure
                assert 'mean' in stats
                assert 'median' in stats
                assert 'std' in stats
                assert 'min' in stats
                assert 'max' in stats
                assert 'fps' in stats
                assert 'iterations' in stats
                
                # Check values
                assert stats['iterations'] == 10
                assert stats['fps'] > 0
                assert stats['mean'] > 0
    
    def test_memory_usage_benchmark(self, mock_mlflow_run, device):
        """Test memory usage benchmarking."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_model.return_value = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device)
            }
            
            with patch('utils.utils.load_model', return_value=mock_model):
                stats = benchmark.benchmark_memory_usage(num_iterations=5)
                
                # Check stats structure
                assert 'baseline_memory_mb' in stats
                assert 'mean_usage_mb' in stats
                assert 'max_usage_mb' in stats
                assert 'std_usage_mb' in stats
                assert 'iterations' in stats
                
                # Check values
                assert stats['iterations'] == 5
                assert stats['baseline_memory_mb'] >= 0
                assert stats['mean_usage_mb'] >= 0
                assert stats['max_usage_mb'] >= 0
    
    def test_batch_processing_benchmark(self, mock_mlflow_run, device):
        """Test batch processing benchmarking."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_model.return_value = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device)
            }
            
            with patch('utils.utils.load_model', return_value=mock_model):
                stats = benchmark.benchmark_batch_processing(batch_sizes=[1, 2])
                
                # Check stats structure
                assert 1 in stats
                assert 2 in stats
                
                for batch_size, batch_stats in stats.items():
                    assert 'mean_inference_time' in batch_stats
                    assert 'fps' in batch_stats
                    assert 'throughput' in batch_stats
                    assert 'status' in batch_stats
                    assert batch_stats['status'] == 'success'
    
    def test_spiking_activity_benchmark(self, mock_mlflow_run, device):
        """Test spiking activity benchmarking."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            # Mock model with spikes
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_model.return_value = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device),
                'spikes': torch.rand(1, 32, 45, 45, device=device)
            }
            
            with patch('utils.utils.load_model', return_value=mock_model):
                stats = benchmark.benchmark_spiking_activity(num_iterations=10)
                
                # Check stats structure
                assert 'mean_spike_rate' in stats
                assert 'median_spike_rate' in stats
                assert 'std_spike_rate' in stats
                assert 'min_spike_rate' in stats
                assert 'max_spike_rate' in stats
                assert 'iterations' in stats
                
                # Check values
                assert stats['iterations'] == 10
                assert 0 <= stats['mean_spike_rate'] <= 1
                assert 0 <= stats['min_spike_rate'] <= 1
                assert 0 <= stats['max_spike_rate'] <= 1
    
    def test_results_saving(self, mock_mlflow_run, temp_dir):
        """Test benchmark results saving."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            # Add some mock results
            benchmark.results['benchmarks']['inference_speed'] = {
                'mean': 0.01,
                'fps': 100.0,
                'iterations': 10
            }
            
            # Save results
            json_path = benchmark.save_results(output_dir=temp_dir)
            
            # Check that file was created
            assert os.path.exists(json_path)
            assert json_path.endswith('.json')
            
            # Check file content
            import json
            with open(json_path, 'r') as f:
                data = json.load(f)
                assert data['run_id'] == "test_run_id_12345"
                assert 'benchmarks' in data
                assert 'inference_speed' in data['benchmarks']


class TestDeploymentIntegration:
    """Integration tests for deployment functionality."""
    
    def test_realtime_deployment_integration(self, mock_mlflow_run, device):
        """Test complete real-time deployment integration."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_model.return_value = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device),
                'spikes': torch.rand(1, 32, 45, 45, device=device)
            }
            
            with patch('utils.utils.load_model', return_value=mock_model):
                # Create inference engine
                engine = RealTimeInference(
                    run_id="test_run_id_12345",
                    target_fps=30
                )
                engine.model = mock_model
                
                # Create event source
                event_source = SimulatedEventSource(
                    sensor_size=(180, 180),
                    event_rate=1000
                )
                
                # Test short real-time loop
                start_time = time.time()
                duration = 0.1  # 100ms
                
                while time.time() - start_time < duration:
                    events = event_source.get_events()
                    if events is not None:
                        output = engine.inference_step(events)
                        assert output is not None
                        assert 'flow_vectors' in output
                
                # Check performance stats
                stats = engine.get_performance_stats()
                assert stats['frame_count'] > 0
                assert stats['current_fps'] > 0
    
    def test_hardware_deployment_integration(self, mock_mlflow_run, temp_dir):
        """Test complete hardware deployment integration."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            # Mock model
            mock_model = Mock()
            mock_model.state_dict.return_value = {}
            mock_model.named_parameters.return_value = [
                ('weight', torch.randn(32, 2, 3, 3)),
                ('thresh', torch.randn(32, 1, 1))
            ]
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = None
            
            with patch('utils.utils.load_model', return_value=mock_model), \
                 patch('torch.save') as mock_save:
                
                # Test CPU deployment
                deployment = HardwareDeployment(
                    run_id="test_run_id_12345",
                    target_hardware="cpu"
                )
                
                package = deployment.deploy_for_cpu()
                script_path = deployment.create_deployment_script("cpu")
                
                # Check deployment package
                assert package['target_hardware'] == 'cpu'
                assert 'model_path' in package
                
                # Check deployment script
                assert os.path.exists(script_path)
                assert script_path.endswith('.py')
    
    def test_benchmark_integration(self, mock_mlflow_run, device):
        """Test complete benchmark integration."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_model.return_value = {
                'flow_vectors': torch.randn(1, 8, 1, 1, device=device),
                'spikes': torch.rand(1, 32, 45, 45, device=device)
            }
            
            with patch('utils.utils.load_model', return_value=mock_model):
                benchmark = PerformanceBenchmark(
                    run_id="test_run_id_12345"
                )
                
                # Run all benchmarks
                benchmark.benchmark_inference_speed(num_iterations=5, warmup=1)
                benchmark.benchmark_memory_usage(num_iterations=3)
                benchmark.benchmark_batch_processing(batch_sizes=[1, 2])
                benchmark.benchmark_spiking_activity(num_iterations=5)
                
                # Check that all benchmarks were run
                assert 'inference_speed' in benchmark.results['benchmarks']
                assert 'memory_usage' in benchmark.results['benchmarks']
                assert 'batch_processing' in benchmark.results['benchmarks']
                assert 'spiking_activity' in benchmark.results['benchmarks']
                
                # Print summary
                benchmark.print_summary()


class TestDeploymentErrorHandling:
    """Test deployment error handling."""
    
    def test_realtime_inference_errors(self, mock_mlflow_run):
        """Test real-time inference error handling."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            engine = RealTimeInference(
                run_id="test_run_id_12345",
                target_fps=30
            )
            
            # Test with invalid event data
            invalid_events = {"invalid": "data"}
            output = engine.inference_step(invalid_events)
            assert output is None
            
            # Test with None events
            output = engine.inference_step(None)
            assert output is None
    
    def test_hardware_deployment_errors(self, mock_mlflow_run):
        """Test hardware deployment error handling."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            deployment = HardwareDeployment(
                run_id="test_run_id_12345",
                target_hardware="invalid_hardware"
            )
            
            # Test with invalid hardware type
            with pytest.raises(ValueError):
                deployment.create_deployment_script("invalid_hardware")
    
    def test_benchmark_errors(self, mock_mlflow_run):
        """Test benchmark error handling."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            # Test with invalid model
            with patch('utils.utils.load_model', side_effect=Exception("Model load error")):
                with pytest.raises(SystemExit):
                    benchmark.benchmark_inference_speed(num_iterations=1, warmup=0)
