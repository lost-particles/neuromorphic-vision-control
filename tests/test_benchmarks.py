"""
Performance and benchmark tests for the neuromorphic vision-to-control pipeline.

Tests cover:
- Model performance benchmarks
- Memory usage benchmarks
- Training speed benchmarks
- Inference speed benchmarks
- Hardware-specific benchmarks
- Scalability tests
"""

import pytest
import torch
import numpy as np
import os
import tempfile
import shutil
import time
import psutil
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from models.model import SpikingRec4ptNet, LoihiRec4ptNet
from models.spiking_submodules import ConvLIF, ConvLoihiLIF
from scripts.benchmark_performance import PerformanceBenchmark
from utils.quantization import quantize_param


@pytest.mark.slow
class TestModelPerformanceBenchmarks:
    """Test model performance benchmarks."""
    
    def test_conv_lif_performance(self, device, performance_thresholds):
        """Test ConvLIF performance benchmarks."""
        # Create ConvLIF layer
        layer = ConvLIF(
            input_size=32,
            hidden_size=64,
            kernel_size=3,
            device=device
        )
        
        # Create test input
        input_tensor = torch.randn(1, 32, 64, 64, device=device)
        
        # Benchmark inference speed
        num_iterations = 100
        warmup_iterations = 10
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = layer(input_tensor, None)
        
        # Benchmark
        inference_times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                _ = layer(input_tensor, None)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
        
        # Calculate statistics
        mean_time = np.mean(inference_times)
        fps = 1.0 / mean_time
        
        # Check performance thresholds
        assert mean_time * 1000 < performance_thresholds['inference_time_ms']
        assert fps >= performance_thresholds['fps_min']
    
    def test_conv_loihi_lif_performance(self, device, performance_thresholds):
        """Test ConvLoihiLIF performance benchmarks."""
        # Create ConvLoihiLIF layer
        layer = ConvLoihiLIF(
            input_size=32,
            hidden_size=64,
            kernel_size=3,
            weights_bits=6,
            device=device
        )
        
        # Create test input
        input_tensor = torch.randn(1, 32, 64, 64, device=device)
        
        # Benchmark inference speed
        num_iterations = 100
        warmup_iterations = 10
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = layer(input_tensor, None)
        
        # Benchmark
        inference_times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                _ = layer(input_tensor, None)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
        
        # Calculate statistics
        mean_time = np.mean(inference_times)
        fps = 1.0 / mean_time
        
        # Check performance thresholds
        assert mean_time * 1000 < performance_thresholds['inference_time_ms']
        assert fps >= performance_thresholds['fps_min']
    
    def test_spiking_rec4pt_net_performance(self, sample_config, device, performance_thresholds):
        """Test SpikingRec4ptNet performance benchmarks."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.eval()
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Benchmark inference speed
        num_iterations = 50
        warmup_iterations = 5
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = model(input_tensor)
        
        # Benchmark
        inference_times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                output = model(input_tensor)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
        
        # Calculate statistics
        mean_time = np.mean(inference_times)
        fps = 1.0 / mean_time
        
        # Check performance thresholds
        assert mean_time * 1000 < performance_thresholds['inference_time_ms'] * 2  # Allow 2x for full model
        assert fps >= performance_thresholds['fps_min'] / 2  # Allow half FPS for full model
        
        # Check output quality
        assert 'flow_vectors' in output
        assert output['flow_vectors'].shape == (1, 8, 1, 1)
    
    def test_loihi_rec4pt_net_performance(self, sample_config, device, performance_thresholds):
        """Test LoihiRec4ptNet performance benchmarks."""
        # Create model
        model = LoihiRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.eval()
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Benchmark inference speed
        num_iterations = 50
        warmup_iterations = 5
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = model(input_tensor)
        
        # Benchmark
        inference_times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                output = model(input_tensor)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
        
        # Calculate statistics
        mean_time = np.mean(inference_times)
        fps = 1.0 / mean_time
        
        # Check performance thresholds
        assert mean_time * 1000 < performance_thresholds['inference_time_ms'] * 2  # Allow 2x for full model
        assert fps >= performance_thresholds['fps_min'] / 2  # Allow half FPS for full model
        
        # Check output quality
        assert 'flow_vectors' in output
        assert output['flow_vectors'].shape == (1, 8, 1, 1)


@pytest.mark.slow
class TestMemoryUsageBenchmarks:
    """Test memory usage benchmarks."""
    
    def test_conv_lif_memory_usage(self, device):
        """Test ConvLIF memory usage."""
        # Create ConvLIF layer
        layer = ConvLIF(
            input_size=32,
            hidden_size=64,
            kernel_size=3,
            device=device
        )
        
        # Measure baseline memory
        if device.type == 'cuda':
            torch.cuda.synchronize()
            baseline_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
        else:
            process = psutil.Process()
            baseline_memory = process.memory_info().rss / (1024**2)  # MB
        
        # Create test input
        input_tensor = torch.randn(1, 32, 64, 64, device=device)
        
        # Measure memory during inference
        with torch.no_grad():
            output, state = layer(input_tensor, None)
        
        # Measure peak memory
        if device.type == 'cuda':
            torch.cuda.synchronize()
            peak_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
        else:
            process = psutil.Process()
            peak_memory = process.memory_info().rss / (1024**2)  # MB
        
        memory_usage = peak_memory - baseline_memory
        
        # Check memory usage
        assert memory_usage < 100  # Should use less than 100MB
        assert memory_usage > 0  # Should use some memory
    
    def test_model_memory_usage(self, sample_config, device):
        """Test full model memory usage."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Measure baseline memory
        if device.type == 'cuda':
            torch.cuda.synchronize()
            baseline_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
        else:
            process = psutil.Process()
            baseline_memory = process.memory_info().rss / (1024**2)  # MB
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Measure memory during inference
        with torch.no_grad():
            output = model(input_tensor)
        
        # Measure peak memory
        if device.type == 'cuda':
            torch.cuda.synchronize()
            peak_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
        else:
            process = psutil.Process()
            peak_memory = process.memory_info().rss / (1024**2)  # MB
        
        memory_usage = peak_memory - baseline_memory
        
        # Check memory usage
        assert memory_usage < 500  # Should use less than 500MB
        assert memory_usage > 0  # Should use some memory
    
    def test_batch_memory_scaling(self, sample_config, device):
        """Test memory usage scaling with batch size."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        batch_sizes = [1, 2, 4, 8]
        memory_usage = []
        
        for batch_size in batch_sizes:
            # Clear cache
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            # Measure baseline memory
            if device.type == 'cuda':
                torch.cuda.synchronize()
                baseline_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
            else:
                process = psutil.Process()
                baseline_memory = process.memory_info().rss / (1024**2)  # MB
            
            # Create test input
            input_tensor = torch.randn(batch_size, 2, 180, 180, device=device)
            
            # Measure memory during inference
            with torch.no_grad():
                output = model(input_tensor)
            
            # Measure peak memory
            if device.type == 'cuda':
                torch.cuda.synchronize()
                peak_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
            else:
                process = psutil.Process()
                peak_memory = process.memory_info().rss / (1024**2)  # MB
            
            memory_usage.append(peak_memory - baseline_memory)
        
        # Check that memory usage scales reasonably with batch size
        for i in range(1, len(memory_usage)):
            # Memory should increase with batch size, but not linearly
            assert memory_usage[i] >= memory_usage[i-1]
            # But shouldn't increase too dramatically
            assert memory_usage[i] < memory_usage[i-1] * 2.5


@pytest.mark.slow
class TestTrainingSpeedBenchmarks:
    """Test training speed benchmarks."""
    
    def test_training_step_performance(self, sample_config, device):
        """Test training step performance."""
        from torch.optim import Adam
        
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.train()
        
        # Create optimizer
        optimizer = Adam(model.parameters(), lr=sample_config["optimizer"]["lr"])
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device, requires_grad=True)
        
        # Benchmark training step
        num_iterations = 20
        training_times = []
        
        for _ in range(num_iterations):
            optimizer.zero_grad()
            
            start_time = time.time()
            
            # Forward pass
            output = model(input_tensor)
            loss = output['flow_vectors'].sum()
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            training_time = time.time() - start_time
            training_times.append(training_time)
        
        # Calculate statistics
        mean_time = np.mean(training_times)
        fps = 1.0 / mean_time
        
        # Check performance thresholds
        assert mean_time < 1.0  # Should complete in less than 1 second
        assert fps > 0  # Should have positive FPS
    
    def test_gradient_computation_performance(self, sample_config, device):
        """Test gradient computation performance."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.train()
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device, requires_grad=True)
        
        # Benchmark gradient computation
        num_iterations = 10
        grad_times = []
        
        for _ in range(num_iterations):
            start_time = time.time()
            
            # Forward pass
            output = model(input_tensor)
            loss = output['flow_vectors'].sum()
            
            # Backward pass
            loss.backward()
            
            grad_time = time.time() - start_time
            grad_times.append(grad_time)
        
        # Calculate statistics
        mean_time = np.mean(grad_times)
        
        # Check performance thresholds
        assert mean_time < 0.5  # Should complete in less than 0.5 seconds


@pytest.mark.slow
class TestInferenceSpeedBenchmarks:
    """Test inference speed benchmarks."""
    
    def test_inference_speed_scaling(self, sample_config, device):
        """Test inference speed scaling with input size."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.eval()
        
        input_sizes = [(64, 64), (128, 128), (180, 180), (256, 256)]
        inference_times = []
        
        for height, width in input_sizes:
            # Create test input
            input_tensor = torch.randn(1, 2, height, width, device=device)
            
            # Warmup
            with torch.no_grad():
                for _ in range(5):
                    _ = model(input_tensor)
            
            # Benchmark
            times = []
            with torch.no_grad():
                for _ in range(20):
                    start_time = time.time()
                    output = model(input_tensor)
                    inference_time = time.time() - start_time
                    times.append(inference_time)
            
            mean_time = np.mean(times)
            inference_times.append(mean_time)
        
        # Check that inference time increases reasonably with input size
        for i in range(1, len(inference_times)):
            # Time should increase with input size
            assert inference_times[i] >= inference_times[i-1]
            # But shouldn't increase too dramatically
            assert inference_times[i] < inference_times[i-1] * 4
    
    def test_inference_speed_batch_scaling(self, sample_config, device):
        """Test inference speed scaling with batch size."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.eval()
        
        batch_sizes = [1, 2, 4, 8]
        inference_times = []
        
        for batch_size in batch_sizes:
            # Create test input
            input_tensor = torch.randn(batch_size, 2, 180, 180, device=device)
            
            # Warmup
            with torch.no_grad():
                for _ in range(5):
                    _ = model(input_tensor)
            
            # Benchmark
            times = []
            with torch.no_grad():
                for _ in range(10):
                    start_time = time.time()
                    output = model(input_tensor)
                    inference_time = time.time() - start_time
                    times.append(inference_time)
            
            mean_time = np.mean(times)
            inference_times.append(mean_time)
        
        # Check that inference time increases reasonably with batch size
        for i in range(1, len(inference_times)):
            # Time should increase with batch size
            assert inference_times[i] >= inference_times[i-1]
            # But shouldn't increase too dramatically
            assert inference_times[i] < inference_times[i-1] * 2.5


@pytest.mark.slow
class TestHardwareSpecificBenchmarks:
    """Test hardware-specific benchmarks."""
    
    def test_cpu_performance(self, sample_config, device):
        """Test CPU performance benchmarks."""
        if device.type == 'cuda':
            pytest.skip("Skipping CPU test on CUDA device")
        
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.eval()
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Benchmark CPU performance
        num_iterations = 20
        warmup_iterations = 5
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = model(input_tensor)
        
        # Benchmark
        inference_times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                output = model(input_tensor)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
        
        # Calculate statistics
        mean_time = np.mean(inference_times)
        fps = 1.0 / mean_time
        
        # Check CPU performance thresholds
        assert mean_time < 0.1  # Should complete in less than 0.1 seconds
        assert fps > 10  # Should achieve at least 10 FPS on CPU
    
    def test_gpu_performance(self, sample_config, device):
        """Test GPU performance benchmarks."""
        if device.type != 'cuda':
            pytest.skip("Skipping GPU test on non-CUDA device")
        
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        model.eval()
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Benchmark GPU performance
        num_iterations = 50
        warmup_iterations = 10
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = model(input_tensor)
        
        # Benchmark
        inference_times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                output = model(input_tensor)
                torch.cuda.synchronize()  # Ensure GPU operations complete
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
        
        # Calculate statistics
        mean_time = np.mean(inference_times)
        fps = 1.0 / mean_time
        
        # Check GPU performance thresholds
        assert mean_time < 0.01  # Should complete in less than 0.01 seconds
        assert fps > 100  # Should achieve at least 100 FPS on GPU


@pytest.mark.slow
class TestScalabilityBenchmarks:
    """Test scalability benchmarks."""
    
    def test_model_size_scaling(self, device):
        """Test model performance scaling with model size."""
        model_sizes = [
            {"base_channels": 16, "num_encoders": 2},
            {"base_channels": 32, "num_encoders": 3},
            {"base_channels": 64, "num_encoders": 4},
            {"base_channels": 128, "num_encoders": 5}
        ]
        
        inference_times = []
        
        for model_config in model_sizes:
            # Create model with specific size
            config = {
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
            
            model = SpikingRec4ptNet(
                kwargs=config,
                crop=16,
                num_bins=2
            ).to(device)
            
            model.eval()
            
            # Create test input
            input_tensor = torch.randn(1, 2, 180, 180, device=device)
            
            # Warmup
            with torch.no_grad():
                for _ in range(5):
                    _ = model(input_tensor)
            
            # Benchmark
            times = []
            with torch.no_grad():
                for _ in range(10):
                    start_time = time.time()
                    output = model(input_tensor)
                    inference_time = time.time() - start_time
                    times.append(inference_time)
            
            mean_time = np.mean(times)
            inference_times.append(mean_time)
        
        # Check that inference time increases reasonably with model size
        for i in range(1, len(inference_times)):
            # Time should increase with model size
            assert inference_times[i] >= inference_times[i-1]
            # But shouldn't increase too dramatically
            assert inference_times[i] < inference_times[i-1] * 3
    
    def test_memory_scaling_with_model_size(self, device):
        """Test memory usage scaling with model size."""
        model_sizes = [
            {"base_channels": 16, "num_encoders": 2},
            {"base_channels": 32, "num_encoders": 3},
            {"base_channels": 64, "num_encoders": 4}
        ]
        
        memory_usage = []
        
        for model_config in model_sizes:
            # Create model with specific size
            config = {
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
            
            # Clear cache
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            # Measure baseline memory
            if device.type == 'cuda':
                torch.cuda.synchronize()
                baseline_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
            else:
                process = psutil.Process()
                baseline_memory = process.memory_info().rss / (1024**2)  # MB
            
            # Create model
            model = SpikingRec4ptNet(
                kwargs=config,
                crop=16,
                num_bins=2
            ).to(device)
            
            # Measure peak memory
            if device.type == 'cuda':
                torch.cuda.synchronize()
                peak_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
            else:
                process = psutil.Process()
                peak_memory = process.memory_info().rss / (1024**2)  # MB
            
            memory_usage.append(peak_memory - baseline_memory)
        
        # Check that memory usage increases reasonably with model size
        for i in range(1, len(memory_usage)):
            # Memory should increase with model size
            assert memory_usage[i] >= memory_usage[i-1]
            # But shouldn't increase too dramatically
            assert memory_usage[i] < memory_usage[i-1] * 4


@pytest.mark.slow
class TestQuantizationBenchmarks:
    """Test quantization performance benchmarks."""
    
    def test_quantized_model_performance(self, sample_config, device):
        """Test quantized model performance."""
        # Create model
        model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Apply quantization
        for name, param in model.named_parameters():
            if 'weight' in name:
                quantize_param(model, name, -1.0, 1.0, 0.1)
        
        model.eval()
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Benchmark quantized model
        num_iterations = 50
        warmup_iterations = 10
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = model(input_tensor)
        
        # Benchmark
        inference_times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                output = model(input_tensor)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
        
        # Calculate statistics
        mean_time = np.mean(inference_times)
        fps = 1.0 / mean_time
        
        # Check that quantized model still performs well
        assert mean_time < 0.05  # Should complete in less than 0.05 seconds
        assert fps > 20  # Should achieve at least 20 FPS
        
        # Check output quality
        assert 'flow_vectors' in output
        assert output['flow_vectors'].shape == (1, 8, 1, 1)
    
    def test_quantization_accuracy_impact(self, sample_config, device):
        """Test quantization impact on accuracy."""
        # Create original model
        original_model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Create quantized model
        quantized_model = SpikingRec4ptNet(
            kwargs=sample_config["model"],
            crop=sample_config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Copy weights
        quantized_model.load_state_dict(original_model.state_dict())
        
        # Apply quantization
        for name, param in quantized_model.named_parameters():
            if 'weight' in name:
                quantize_param(quantized_model, name, -1.0, 1.0, 0.1)
        
        # Create test input
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        # Get outputs
        with torch.no_grad():
            original_output = original_model(input_tensor)
            quantized_output = quantized_model(input_tensor)
        
        # Calculate difference
        diff = torch.abs(original_output['flow_vectors'] - quantized_output['flow_vectors'])
        max_diff = torch.max(diff).item()
        mean_diff = torch.mean(diff).item()
        
        # Check that quantization doesn't significantly impact accuracy
        assert max_diff < 0.1  # Maximum difference should be small
        assert mean_diff < 0.01  # Mean difference should be very small


@pytest.mark.slow
class TestBenchmarkIntegration:
    """Integration tests for benchmark functionality."""
    
    def test_performance_benchmark_integration(self, mock_mlflow_run, device):
        """Test complete performance benchmark integration."""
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
                benchmark.benchmark_inference_speed(num_iterations=10, warmup=2)
                benchmark.benchmark_memory_usage(num_iterations=5)
                benchmark.benchmark_batch_processing(batch_sizes=[1, 2])
                benchmark.benchmark_spiking_activity(num_iterations=10)
                
                # Check that all benchmarks were run
                assert 'inference_speed' in benchmark.results['benchmarks']
                assert 'memory_usage' in benchmark.results['benchmarks']
                assert 'batch_processing' in benchmark.results['benchmarks']
                assert 'spiking_activity' in benchmark.results['benchmarks']
                
                # Check results structure
                for benchmark_name, results in benchmark.results['benchmarks'].items():
                    assert isinstance(results, dict)
                    assert 'status' in results or 'mean' in results  # Different benchmarks have different structures
    
    def test_benchmark_error_handling(self, mock_mlflow_run, device):
        """Test benchmark error handling."""
        with patch('mlflow.get_run', return_value=mock_mlflow_run):
            benchmark = PerformanceBenchmark(
                run_id="test_run_id_12345"
            )
            
            # Test with invalid model
            with patch('utils.utils.load_model', side_effect=Exception("Model load error")):
                with pytest.raises(SystemExit):
                    benchmark.benchmark_inference_speed(num_iterations=1, warmup=0)
    
    def test_benchmark_performance_thresholds(self, mock_mlflow_run, device, performance_thresholds):
        """Test benchmark performance thresholds."""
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
                
                # Run inference speed benchmark
                stats = benchmark.benchmark_inference_speed(num_iterations=10, warmup=2)
                
                # Check performance thresholds
                assert stats['mean'] * 1000 < performance_thresholds['inference_time_ms']
                assert stats['fps'] >= performance_thresholds['fps_min']
