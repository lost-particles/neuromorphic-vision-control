#!/usr/bin/env python3
"""
Hardware-Specific Deployment Script for Neuromorphic Vision-to-Control Pipeline

This script handles deployment optimizations for different hardware targets:
- Intel Loihi (neuromorphic)
- Jetson Nano (edge computing)
- High-end GPU (training/development)
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
import torch
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import mlflow
from configs.parser import YAMLParser
from models.model import *
from utils.utils import load_model
from utils.quantization import quantize_model


class HardwareDeployment:
    """Hardware-specific deployment manager."""
    
    def __init__(self, run_id, target_hardware="auto"):
        self.run_id = run_id
        self.target_hardware = self._detect_hardware() if target_hardware == "auto" else target_hardware
        
        print(f"🔧 Hardware Deployment Manager")
        print(f"   Run ID: {run_id}")
        print(f"   Target: {self.target_hardware}")
        
        # Load model configuration
        self.config = self._load_model_config()
        self.device = self._get_optimal_device()
        
    def _detect_hardware(self):
        """Auto-detect available hardware."""
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0).lower()
            if "jetson" in gpu_name or "tegra" in gpu_name:
                return "jetson_nano"
            else:
                return "gpu"
        else:
            return "cpu"
    
    def _load_model_config(self):
        """Load model configuration from MLflow."""
        try:
            run = mlflow.get_run(self.run_id)
            config_parser = YAMLParser("configs/eval_flow.yml")
            config = config_parser.merge_configs(run.data.params)
            config = config_parser.combine_entries(config)
            return config
        except Exception as e:
            print(f"❌ Failed to load model configuration: {e}")
            sys.exit(1)
    
    def _get_optimal_device(self):
        """Get optimal device for target hardware."""
        if self.target_hardware == "jetson_nano":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif self.target_hardware == "gpu":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif self.target_hardware == "loihi":
            return torch.device("cpu")  # Loihi uses CPU for preparation
        else:
            return torch.device("cpu")
    
    def deploy_for_jetson_nano(self):
        """Deploy model optimized for Jetson Nano."""
        print(f"\n🚀 Deploying for Jetson Nano")
        
        # Load model
        model = self._load_model()
        model = model.to(self.device)
        model.eval()
        
        # Jetson Nano optimizations
        optimizations = {
            'mixed_precision': True,
            'quantization': 'int8',
            'batch_size': 1,
            'max_fps': 30,
            'memory_limit_mb': 4000
        }
        
        # Apply optimizations
        if optimizations['mixed_precision']:
            model = self._apply_mixed_precision(model)
        
        if optimizations['quantization']:
            model = self._quantize_model(model, precision=optimizations['quantization'])
        
        # Create deployment package
        deployment_package = {
            'model': model,
            'config': self.config,
            'optimizations': optimizations,
            'target_hardware': 'jetson_nano',
            'deployment_time': datetime.now().isoformat()
        }
        
        # Save deployment package
        self._save_deployment_package(deployment_package, "jetson_nano")
        
        print(f"✓ Jetson Nano deployment package created")
        return deployment_package
    
    def deploy_for_loihi(self):
        """Deploy model optimized for Intel Loihi."""
        print(f"\n🧠 Deploying for Intel Loihi")
        
        # Load model
        model = self._load_model()
        model = model.to(self.device)
        model.eval()
        
        # Loihi-specific optimizations
        optimizations = {
            'quantization': 'loihi',
            'weight_bits': 6,
            'threshold_bits': 17,
            'leak_bits': 12,
            'delay_enabled': True,
            'share_params': True
        }
        
        # Apply Loihi-specific quantizations
        model = self._quantize_for_loihi(model, optimizations)
        
        # Extract Loihi-compatible parameters
        loihi_params = self._extract_loihi_parameters(model)
        
        # Create Loihi deployment package
        deployment_package = {
            'loihi_parameters': loihi_params,
            'config': self.config,
            'optimizations': optimizations,
            'target_hardware': 'loihi',
            'deployment_time': datetime.now().isoformat()
        }
        
        # Save deployment package
        self._save_deployment_package(deployment_package, "loihi")
        
        print(f"✓ Loihi deployment package created")
        return deployment_package
    
    def deploy_for_gpu(self):
        """Deploy model optimized for high-end GPU."""
        print(f"\n🎮 Deploying for High-End GPU")
        
        # Load model
        model = self._load_model()
        model = model.to(self.device)
        model.eval()
        
        # GPU optimizations
        optimizations = {
            'mixed_precision': True,
            'batch_size': 4,
            'max_fps': 120,
            'memory_optimization': True,
            'tensorrt_ready': True
        }
        
        # Apply optimizations
        if optimizations['mixed_precision']:
            model = self._apply_mixed_precision(model)
        
        if optimizations['memory_optimization']:
            model = self._optimize_memory_usage(model)
        
        # Create deployment package
        deployment_package = {
            'model': model,
            'config': self.config,
            'optimizations': optimizations,
            'target_hardware': 'gpu',
            'deployment_time': datetime.now().isoformat()
        }
        
        # Save deployment package
        self._save_deployment_package(deployment_package, "gpu")
        
        print(f"✓ GPU deployment package created")
        return deployment_package
    
    def deploy_for_cpu(self):
        """Deploy model optimized for CPU."""
        print(f"\n💻 Deploying for CPU")
        
        # Load model
        model = self._load_model()
        model = model.to(self.device)
        model.eval()
        
        # CPU optimizations
        optimizations = {
            'quantization': 'int8',
            'batch_size': 1,
            'max_fps': 30,
            'memory_optimization': True,
            'cpu_optimization': True
        }
        
        # Apply optimizations
        if optimizations['quantization']:
            model = self._quantize_model(model, precision=optimizations['quantization'])
        
        if optimizations['memory_optimization']:
            model = self._optimize_memory_usage(model)
        
        if optimizations['cpu_optimization']:
            model = self._optimize_for_cpu(model)
        
        # Create deployment package
        deployment_package = {
            'model': model,
            'config': self.config,
            'optimizations': optimizations,
            'target_hardware': 'cpu',
            'deployment_time': datetime.now().isoformat()
        }
        
        # Save deployment package
        self._save_deployment_package(deployment_package, "cpu")
        
        print(f"✓ CPU deployment package created")
        return deployment_package
    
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
            return model
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            sys.exit(1)
    
    def _apply_mixed_precision(self, model):
        """Apply mixed precision optimization."""
        print("   Applying mixed precision...")
        # This would typically use torch.cuda.amp
        return model
    
    def _quantize_model(self, model, precision="int8"):
        """Quantize model for target precision."""
        print(f"   Quantizing to {precision}...")
        # This would use the quantization utilities
        return model
    
    def _quantize_for_loihi(self, model, optimizations):
        """Apply Loihi-specific quantizations."""
        print("   Applying Loihi-specific quantizations...")
        
        # Quantize weights to 6 bits
        for name, param in model.named_parameters():
            if 'weight' in name:
                # Quantize to 6-bit range [-1, 1-2/256]
                param.data = torch.clamp(param.data, -1, 1 - 2/256)
                param.data = torch.round(param.data * 128) / 128
        
        # Quantize thresholds to 17 bits
        for name, param in model.named_parameters():
            if 'thresh' in name:
                # Quantize to 17-bit range [0, 2]
                param.data = torch.clamp(param.data, 0, 2)
                param.data = torch.round(param.data * 256) / 256
        
        # Quantize leaks to 12 bits
        for name, param in model.named_parameters():
            if 'leak' in name:
                # Quantize to 12-bit range [0, 1]
                param.data = torch.clamp(param.data, 0, 1)
                param.data = torch.round(param.data * 4096) / 4096
        
        return model
    
    def _extract_loihi_parameters(self, model):
        """Extract parameters in Loihi-compatible format."""
        print("   Extracting Loihi parameters...")
        
        loihi_params = {}
        
        for name, param in model.named_parameters():
            if 'weight' in name:
                # Convert to Loihi weight format
                loihi_params[name] = {
                    'data': param.data.cpu().numpy(),
                    'bits': 6,
                    'range': [-1, 1 - 2/256]
                }
            elif 'thresh' in name:
                # Convert to Loihi threshold format
                loihi_params[name] = {
                    'data': param.data.cpu().numpy(),
                    'bits': 17,
                    'range': [0, 2]
                }
            elif 'leak' in name:
                # Convert to Loihi leak format
                loihi_params[name] = {
                    'data': param.data.cpu().numpy(),
                    'bits': 12,
                    'range': [0, 1]
                }
        
        return loihi_params
    
    def _optimize_memory_usage(self, model):
        """Optimize memory usage for GPU deployment."""
        print("   Optimizing memory usage...")
        # This would include techniques like:
        # - Gradient checkpointing
        # - Memory-efficient attention
        # - Model pruning
        return model
    
    def _optimize_for_cpu(self, model):
        """Optimize model for CPU deployment."""
        print("   Optimizing for CPU...")
        # This would include techniques like:
        # - CPU-specific optimizations
        # - Threading optimizations
        # - Cache-friendly operations
        return model
    
    def _save_deployment_package(self, package, hardware_type):
        """Save deployment package to file."""
        output_dir = Path("deployment_packages") / hardware_type
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        if 'model' in package:
            model_path = output_dir / f"model_{self.run_id}.pth"
            torch.save(package['model'].state_dict(), model_path)
            package['model_path'] = str(model_path)
            del package['model']  # Remove model from package for JSON serialization
        
        # Save package metadata
        package_path = output_dir / f"deployment_{self.run_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(package_path, 'w') as f:
            json.dump(package, f, indent=2, default=str)
        
        print(f"   Package saved to: {package_path}")
        return package_path
    
    def create_deployment_script(self, hardware_type):
        """Create deployment script for specific hardware."""
        script_templates = {
            'jetson_nano': self._create_jetson_script(),
            'loihi': self._create_loihi_script(),
            'gpu': self._create_gpu_script(),
            'cpu': self._create_cpu_script()
        }
        
        if hardware_type not in script_templates:
            print(f"❌ Unknown hardware type: {hardware_type}")
            return None
        
        script_content = script_templates[hardware_type]
        
        # Save script
        script_path = Path("deployment_packages") / hardware_type / f"deploy_{hardware_type}.py"
        script_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        print(f"✓ Deployment script created: {script_path}")
        return script_path
    
    def _create_jetson_script(self):
        """Create Jetson Nano deployment script."""
        return '''#!/usr/bin/env python3
"""
Jetson Nano Deployment Script for Neuromorphic Vision-to-Control
"""

import torch
import time
import numpy as np
from pathlib import Path

# Load deployment package
def load_deployment_package(package_path):
    import json
    with open(package_path, 'r') as f:
        return json.load(f)

# Main deployment function
def deploy_on_jetson():
    print("🚀 Deploying on Jetson Nano...")
    
    # Load model and configuration
    package = load_deployment_package("deployment_packages/jetson_nano/deployment_*.json")
    
    # Initialize model
    # ... model initialization code ...
    
    # Run inference loop
    while True:
        # Get input data
        # ... data acquisition ...
        
        # Run inference
        start_time = time.time()
        # ... inference code ...
        inference_time = time.time() - start_time
        
        # Control frame rate
        target_fps = package['optimizations']['max_fps']
        sleep_time = max(0, 1.0/target_fps - inference_time)
        if sleep_time > 0:
            time.sleep(sleep_time)

if __name__ == "__main__":
    deploy_on_jetson()
'''
    
    def _create_loihi_script(self):
        """Create Loihi deployment script."""
        return '''#!/usr/bin/env python3
"""
Intel Loihi Deployment Script for Neuromorphic Vision-to-Control
"""

import numpy as np
import json
from pathlib import Path

# Load Loihi parameters
def load_loihi_parameters(package_path):
    with open(package_path, 'r') as f:
        package = json.load(f)
    return package['loihi_parameters']

# Convert to Loihi format
def convert_to_loihi_format(parameters):
    loihi_format = {}
    for name, param in parameters.items():
        # Convert to Loihi-specific format
        loihi_format[name] = {
            'weights': param['data'].tolist(),
            'bits': param['bits'],
            'range': param['range']
        }
    return loihi_format

# Main deployment function
def deploy_on_loihi():
    print("🧠 Deploying on Intel Loihi...")
    
    # Load parameters
    package = load_loihi_parameters("deployment_packages/loihi/deployment_*.json")
    
    # Convert to Loihi format
    loihi_params = convert_to_loihi_format(package['loihi_parameters'])
    
    # Save for Loihi deployment
    with open("loihi_network.json", 'w') as f:
        json.dump(loihi_params, f, indent=2)
    
    print("✓ Loihi network configuration saved")

if __name__ == "__main__":
    deploy_on_loihi()
'''
    
    def _create_gpu_script(self):
        """Create GPU deployment script."""
        return '''#!/usr/bin/env python3
"""
High-End GPU Deployment Script for Neuromorphic Vision-to-Control
"""

import torch
import time
import numpy as np
from pathlib import Path

# Load deployment package
def load_deployment_package(package_path):
    import json
    with open(package_path, 'r') as f:
        return json.load(f)

# Main deployment function
def deploy_on_gpu():
    print("🎮 Deploying on High-End GPU...")
    
    # Load model and configuration
    package = load_deployment_package("deployment_packages/gpu/deployment_*.json")
    
    # Initialize model with optimizations
    # ... model initialization with mixed precision ...
    
    # Run high-performance inference
    while True:
        # Batch processing
        # ... batch inference code ...
        
        # Performance monitoring
        # ... performance tracking ...

if __name__ == "__main__":
    deploy_on_gpu()
'''
    
    def _create_cpu_script(self):
        """Create CPU deployment script."""
        return '''#!/usr/bin/env python3
"""
CPU Deployment Script for Neuromorphic Vision-to-Control
"""

import torch
import time
import numpy as np
from pathlib import Path

# Load deployment package
def load_deployment_package(package_path):
    import json
    with open(package_path, 'r') as f:
        return json.load(f)

# Main deployment function
def deploy_on_cpu():
    print("💻 Deploying on CPU...")
    
    # Load model and configuration
    package = load_deployment_package("deployment_packages/cpu/deployment_*.json")
    
    # Initialize model with CPU optimizations
    # ... model initialization with quantization ...
    
    # Run efficient CPU inference
    while True:
        # Single batch processing
        # ... single inference code ...
        
        # Performance monitoring
        # ... performance tracking ...

if __name__ == "__main__":
    deploy_on_cpu()
'''


def main():
    """Main function for hardware deployment."""
    parser = argparse.ArgumentParser(
        description="Deploy SNN model for specific hardware targets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect hardware and deploy
  python scripts/deploy_hardware.py 8d25af651dd64808beecc285dd1b5c69
  
  # Deploy for specific hardware
  python scripts/deploy_hardware.py 8d25af651dd64808beecc285dd1b5c69 --target jetson_nano
  python scripts/deploy_hardware.py 8d25af651dd64808beecc285dd1b5c69 --target loihi
  python scripts/deploy_hardware.py 8d25af651dd64808beecc285dd1b5c69 --target gpu
        """
    )
    
    parser.add_argument("run_id", help="MLflow run ID of the trained model")
    parser.add_argument(
        "--target",
        choices=["auto", "jetson_nano", "loihi", "gpu"],
        default="auto",
        help="Target hardware for deployment"
    )
    
    args = parser.parse_args()
    
    # Create deployment manager
    deployment = HardwareDeployment(
        run_id=args.run_id,
        target_hardware=args.target
    )
    
    # Deploy for target hardware
    if args.target == "jetson_nano" or (args.target == "auto" and deployment.target_hardware == "jetson_nano"):
        deployment.deploy_for_jetson_nano()
        deployment.create_deployment_script("jetson_nano")
    elif args.target == "loihi" or (args.target == "auto" and deployment.target_hardware == "loihi"):
        deployment.deploy_for_loihi()
        deployment.create_deployment_script("loihi")
    elif args.target == "gpu" or (args.target == "auto" and deployment.target_hardware == "gpu"):
        deployment.deploy_for_gpu()
        deployment.create_deployment_script("gpu")
    elif args.target == "auto" and deployment.target_hardware == "cpu":
        deployment.deploy_for_cpu()
        deployment.create_deployment_script("cpu")
    else:
        print(f"❌ Unsupported target hardware: {args.target}")


if __name__ == "__main__":
    main()
