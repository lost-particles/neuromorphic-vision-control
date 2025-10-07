#!/usr/bin/env python3
"""
Performance Benchmarking Script for Neuromorphic Vision-to-Control Pipeline

This script benchmarks the performance of trained SNN models across different
hardware configurations and deployment scenarios.
"""

import os
import sys
import time
import argparse
import json
import statistics
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import psutil
try:
    import GPUtil
except ImportError:
    GPUtil = None

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import mlflow
from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from models.model import *
from utils.utils import load_model


class PerformanceBenchmark:
    """Comprehensive performance benchmarking for SNN models."""
    
    def __init__(self, run_id, config_path="configs/eval_flow.yml"):
        self.run_id = run_id
        self.results = {
            'run_id': run_id,
            'timestamp': datetime.now().isoformat(),
            'hardware_info': self._get_hardware_info(),
            'benchmarks': {}
        }
        
        # Load model and configuration
        self.config_parser = YAMLParser(config_path)
        self.config = self._load_model_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"🔬 Performance Benchmarking Suite")
        print(f"   Run ID: {run_id}")
        print(f"   Device: {self.device}")
        print(f"   Hardware: {self.results['hardware_info']['cpu']}")
        if torch.cuda.is_available():
            print(f"   GPU: {self.results['hardware_info']['gpu']}")
    
    def _get_hardware_info(self):
        """Get hardware information."""
        info = {
            'cpu': f"{psutil.cpu_count()} cores, {psutil.cpu_freq().max:.0f} MHz",
            'memory': f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
            'platform': sys.platform,
            'python_version': sys.version.split()[0]
        }
        
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0)
            info['gpu'] = f"{gpu.name}, {gpu.total_memory / (1024**3):.1f} GB"
            info['cuda_version'] = torch.version.cuda
        else:
            info['gpu'] = "None"
            info['cuda_version'] = "N/A"
        
        return info
    
    def _load_model_config(self):
        """Load model configuration from MLflow."""
        try:
            run = mlflow.get_run(self.run_id)
            config = self.config_parser.merge_configs(run.data.params)
            config = self.config_parser.combine_entries(config)
            return config
        except Exception as e:
            print(f"❌ Failed to load model configuration: {e}")
            sys.exit(1)
    
    def _load_model(self):
        """Load the trained model."""
        try:
            num_bins = 2 if self.config["data"]["voxel"] is None else self.config["data"]["voxel"]
            model = eval(self.config["model"]["name"])(
                self.config["model"].copy(), 
                self.config["data"]["crop"], 
                num_bins
            )
            model = model.to(self.device)
            model = load_model(self.run_id, model, self.device)
            model.eval()
            return model
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            sys.exit(1)
    
    def benchmark_inference_speed(self, num_iterations=100, warmup=10):
        """Benchmark inference speed."""
        print(f"\n🚀 Benchmarking Inference Speed")
        print(f"   Iterations: {num_iterations}")
        print(f"   Warmup: {warmup}")
        
        model = self._load_model()
        
        # Create dummy input
        sensor_size = self.config["loader"]["resolution"]
        dummy_input = torch.randn(1, 2, sensor_size[0], sensor_size[1]).to(self.device)
        
        # Warmup
        print("   Warming up...")
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(dummy_input)
        
        # Benchmark
        print("   Running benchmark...")
        inference_times = []
        
        with torch.no_grad():
            for i in range(num_iterations):
                start_time = time.time()
                output = model(dummy_input)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
                
                if (i + 1) % 20 == 0:
                    print(f"   Progress: {i + 1}/{num_iterations}")
        
        # Calculate statistics
        stats = {
            'mean': statistics.mean(inference_times),
            'median': statistics.median(inference_times),
            'std': statistics.stdev(inference_times),
            'min': min(inference_times),
            'max': max(inference_times),
            'fps': 1.0 / statistics.mean(inference_times),
            'iterations': num_iterations
        }
        
        print(f"   Results:")
        print(f"     Mean inference time: {stats['mean']*1000:.2f} ms")
        print(f"     Median inference time: {stats['median']*1000:.2f} ms")
        print(f"     Std deviation: {stats['std']*1000:.2f} ms")
        print(f"     Estimated FPS: {stats['fps']:.1f}")
        
        self.results['benchmarks']['inference_speed'] = stats
        return stats
    
    def benchmark_memory_usage(self, num_iterations=50):
        """Benchmark memory usage."""
        print(f"\n💾 Benchmarking Memory Usage")
        print(f"   Iterations: {num_iterations}")
        
        model = self._load_model()
        sensor_size = self.config["loader"]["resolution"]
        dummy_input = torch.randn(1, 2, sensor_size[0], sensor_size[1]).to(self.device)
        
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Measure baseline memory
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            baseline_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
        else:
            process = psutil.Process()
            baseline_memory = process.memory_info().rss / (1024**2)  # MB
        
        memory_usage = []
        
        with torch.no_grad():
            for i in range(num_iterations):
                # Run inference
                output = model(dummy_input)
                
                # Measure memory
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    current_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
                else:
                    process = psutil.Process()
                    current_memory = process.memory_info().rss / (1024**2)  # MB
                
                memory_usage.append(current_memory - baseline_memory)
                
                if (i + 1) % 10 == 0:
                    print(f"   Progress: {i + 1}/{num_iterations}")
        
        # Calculate statistics
        stats = {
            'baseline_memory_mb': baseline_memory,
            'mean_usage_mb': statistics.mean(memory_usage),
            'max_usage_mb': max(memory_usage),
            'std_usage_mb': statistics.stdev(memory_usage) if len(memory_usage) > 1 else 0,
            'iterations': num_iterations
        }
        
        print(f"   Results:")
        print(f"     Baseline memory: {stats['baseline_memory_mb']:.1f} MB")
        print(f"     Mean usage: {stats['mean_usage_mb']:.1f} MB")
        print(f"     Max usage: {stats['max_usage_mb']:.1f} MB")
        
        self.results['benchmarks']['memory_usage'] = stats
        return stats
    
    def benchmark_batch_processing(self, batch_sizes=[1, 2, 4, 8]):
        """Benchmark performance with different batch sizes."""
        print(f"\n📦 Benchmarking Batch Processing")
        print(f"   Batch sizes: {batch_sizes}")
        
        model = self._load_model()
        sensor_size = self.config["loader"]["resolution"]
        
        batch_results = {}
        
        for batch_size in batch_sizes:
            print(f"   Testing batch size: {batch_size}")
            
            try:
                # Create dummy input
                dummy_input = torch.randn(batch_size, 2, sensor_size[0], sensor_size[1]).to(self.device)
                
                # Warmup
                with torch.no_grad():
                    for _ in range(5):
                        _ = model(dummy_input)
                
                # Benchmark
                inference_times = []
                with torch.no_grad():
                    for _ in range(20):
                        start_time = time.time()
                        output = model(dummy_input)
                        inference_time = time.time() - start_time
                        inference_times.append(inference_time)
                
                # Calculate statistics
                mean_time = statistics.mean(inference_times)
                fps = batch_size / mean_time
                
                batch_results[batch_size] = {
                    'mean_inference_time': mean_time,
                    'fps': fps,
                    'throughput': fps * batch_size,
                    'status': 'success'
                }
                
                print(f"     Mean time: {mean_time*1000:.2f} ms")
                print(f"     FPS: {fps:.1f}")
                print(f"     Throughput: {fps * batch_size:.1f} samples/sec")
                
            except Exception as e:
                print(f"     ❌ Batch size {batch_size} failed: {str(e)[:100]}...")
                batch_results[batch_size] = {
                    'error': str(e),
                    'status': 'failed'
                }
                # Continue with other batch sizes
                continue
        
        self.results['benchmarks']['batch_processing'] = batch_results
        return batch_results
    
    def benchmark_spiking_activity(self, num_iterations=100):
        """Benchmark spiking activity patterns."""
        print(f"\n⚡ Benchmarking Spiking Activity")
        print(f"   Iterations: {num_iterations}")
        
        model = self._load_model()
        sensor_size = self.config["loader"]["resolution"]
        dummy_input = torch.randn(1, 2, sensor_size[0], sensor_size[1]).to(self.device)
        
        spike_rates = []
        
        with torch.no_grad():
            for i in range(num_iterations):
                output = model(dummy_input)
                
                if 'spikes' in output:
                    spike_rate = output['spikes'].mean().item()
                    spike_rates.append(spike_rate)
                
                if (i + 1) % 20 == 0:
                    print(f"   Progress: {i + 1}/{num_iterations}")
        
        if spike_rates:
            stats = {
                'mean_spike_rate': statistics.mean(spike_rates),
                'median_spike_rate': statistics.median(spike_rates),
                'std_spike_rate': statistics.stdev(spike_rates) if len(spike_rates) > 1 else 0,
                'min_spike_rate': min(spike_rates),
                'max_spike_rate': max(spike_rates),
                'iterations': num_iterations
            }
            
            print(f"   Results:")
            print(f"     Mean spike rate: {stats['mean_spike_rate']:.4f}")
            print(f"     Median spike rate: {stats['median_spike_rate']:.4f}")
            print(f"     Std deviation: {stats['std_spike_rate']:.4f}")
        else:
            stats = {'error': 'No spike data available'}
            print("   No spike data available in model output")
        
        self.results['benchmarks']['spiking_activity'] = stats
        return stats
    
    def benchmark_real_world_scenario(self, data_path=None, num_sequences=10):
        """Benchmark with real-world data scenarios."""
        print(f"\n🌍 Benchmarking Real-World Scenario")
        print(f"   Sequences: {num_sequences}")
        
        if data_path is None:
            data_path = "data/sr_dataset_gt/sr_dataset_test"
        
        # Update config for real data
        config = self.config.copy()
        config["data"]["path"] = data_path
        config["loader"]["batch_size"] = 1
        
        try:
            data = H5Loader(config)
            dataloader = torch.utils.data.DataLoader(
                data,
                batch_size=1,
                collate_fn=data.custom_collate
            )
            
            model = self._load_model()
            
            sequence_times = []
            sequence_spike_rates = []
            
            sequence_count = 0
            for inputs in dataloader:
                if sequence_count >= num_sequences:
                    break
                
                sequence_name = data.files[data.batch_idx[0] % len(data.files)].split("/")[-1].split(".")[0]
                print(f"   Processing sequence: {sequence_name}")
                
                start_time = time.time()
                spike_rates = []
                
                with torch.no_grad():
                    output = model(inputs["net_input"].to(self.device))
                    
                    if 'spikes' in output:
                        spike_rate = output['spikes'].mean().item()
                        spike_rates.append(spike_rate)
                
                sequence_time = time.time() - start_time
                sequence_times.append(sequence_time)
                sequence_spike_rates.extend(spike_rates)
                
                sequence_count += 1
            
            stats = {
                'sequences_processed': sequence_count,
                'mean_sequence_time': statistics.mean(sequence_times),
                'total_time': sum(sequence_times),
                'mean_spike_rate': statistics.mean(sequence_spike_rates) if sequence_spike_rates else 0,
                'data_path': data_path
            }
            
            print(f"   Results:")
            print(f"     Sequences processed: {stats['sequences_processed']}")
            print(f"     Mean sequence time: {stats['mean_sequence_time']:.2f}s")
            print(f"     Total time: {stats['total_time']:.2f}s")
            print(f"     Mean spike rate: {stats['mean_spike_rate']:.4f}")
            
        except Exception as e:
            print(f"   ⚠️  Real-world benchmark failed: {e}")
            stats = {'error': str(e)}
        
        self.results['benchmarks']['real_world_scenario'] = stats
        return stats
    
    def run_complete_benchmark(self, data_path=None):
        """Run complete benchmark suite."""
        print(f"\n{'='*60}")
        print("COMPREHENSIVE PERFORMANCE BENCHMARK")
        print(f"{'='*60}")
        
        # Run all benchmarks
        self.benchmark_inference_speed()
        self.benchmark_memory_usage()
        self.benchmark_batch_processing()
        self.benchmark_spiking_activity()
        self.benchmark_real_world_scenario(data_path)
        
        # Save results
        self.save_results()
        
        # Print summary
        self.print_summary()
    
    def save_results(self, output_dir="benchmark_results"):
        """Save benchmark results to file."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save JSON results
        json_path = output_path / f"benchmark_{self.run_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n💾 Results saved to: {json_path}")
        return json_path
    
    def print_summary(self):
        """Print benchmark summary."""
        print(f"\n{'='*60}")
        print("BENCHMARK SUMMARY")
        print(f"{'='*60}")
        
        if 'inference_speed' in self.results['benchmarks']:
            speed = self.results['benchmarks']['inference_speed']
            print(f"🚀 Inference Speed:")
            print(f"   FPS: {speed['fps']:.1f}")
            print(f"   Latency: {speed['mean']*1000:.1f} ms")
        
        if 'memory_usage' in self.results['benchmarks']:
            memory = self.results['benchmarks']['memory_usage']
            print(f"💾 Memory Usage:")
            print(f"   Peak: {memory['max_usage_mb']:.1f} MB")
            print(f"   Average: {memory['mean_usage_mb']:.1f} MB")
        
        if 'spiking_activity' in self.results['benchmarks']:
            spikes = self.results['benchmarks']['spiking_activity']
            if 'mean_spike_rate' in spikes:
                print(f"⚡ Spiking Activity:")
                print(f"   Mean rate: {spikes['mean_spike_rate']:.4f}")
                print(f"   Range: {spikes['min_spike_rate']:.4f} - {spikes['max_spike_rate']:.4f}")
        
        print(f"\n📊 Hardware: {self.results['hardware_info']['cpu']}")
        if self.results['hardware_info']['gpu'] != "None":
            print(f"🎮 GPU: {self.results['hardware_info']['gpu']}")


def main():
    """Main function for performance benchmarking."""
    parser = argparse.ArgumentParser(
        description="Benchmark SNN model performance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete benchmark
  python scripts/benchmark_performance.py 8d25af651dd64808beecc285dd1b5c69
  
  # Run with specific data path
  python scripts/benchmark_performance.py 8d25af651dd64808beecc285dd1b5c69 --data-path data/sr_dataset_gt/sr_dataset_test
        """
    )
    
    parser.add_argument("run_id", help="MLflow run ID of the trained model")
    parser.add_argument(
        "--data-path",
        help="Path to test data for real-world benchmarking"
    )
    parser.add_argument(
        "--config",
        default="configs/eval_flow.yml",
        help="Configuration file"
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results",
        help="Output directory for results"
    )
    
    args = parser.parse_args()
    
    # Create benchmark suite
    benchmark = PerformanceBenchmark(
        run_id=args.run_id,
        config_path=args.config
    )
    
    # Run complete benchmark
    benchmark.run_complete_benchmark(data_path=args.data_path)


if __name__ == "__main__":
    main()
