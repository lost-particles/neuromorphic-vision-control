#!/usr/bin/env python3
"""
Setup script for the Neuromorphic Vision-to-Control Pipeline

This script handles the complete setup of the project including:
- Environment setup
- Dependency installation
- Dataset downloading
- Configuration validation
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


class ProjectSetup:
    """Handles the complete setup of the neuromorphic vision-to-control project."""
    
    def __init__(self, project_root=None):
        self.project_root = Path(project_root) if project_root else Path(__file__).parent
        self.scripts_dir = self.project_root / "scripts"
        self.data_dir = self.project_root / "data"
        
    def check_python_version(self):
        """Check if Python version is compatible."""
        print("Checking Python version...")
        if sys.version_info < (3, 8):
            print("❌ Python 3.8 or higher is required")
            return False
        print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor} detected")
        return True
    
    def check_gpu_availability(self):
        """Check if GPU is available for training."""
        print("\nChecking GPU availability...")
        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0)
                print(f"✓ CUDA GPU detected: {gpu_name} (Count: {gpu_count})")
                return True
            else:
                print("⚠️  No CUDA GPU detected - training will use CPU (slower)")
                return False
        except ImportError:
            print("⚠️  PyTorch not installed - cannot check GPU availability")
            return False
    
    def install_dependencies(self, use_conda=True, env_name=None):
        """Install project dependencies using conda environment."""
        print("\nInstalling dependencies...")
        
        if use_conda:
            print("Using conda for environment setup...")
            try:
                # Check if env.yaml exists
                env_file = self.project_root / "env.yaml"
                if not env_file.exists():
                    print("❌ env.yaml not found. Please ensure the file exists.")
                    return False
                
                # Create conda environment
                cmd = ["conda", "env", "create", "-f", "env.yaml"]
                if env_name:
                    cmd.extend(["--name", env_name])
                
                subprocess.run(cmd, check=True, cwd=self.project_root)
                print("✓ Conda environment created successfully")
                return True
            except subprocess.CalledProcessError as e:
                print(f"❌ Conda environment creation failed: {e}")
                return False
            except FileNotFoundError:
                print("❌ Conda not found. Please install conda or miniconda first.")
                print("   Download from: https://docs.conda.io/en/latest/miniconda.html")
                return False
        else:
            print("❌ This project requires conda for proper dependency management.")
            print("   Please use: python setup.py --use-conda")
            return False
    
    def download_dataset(self, skip_download=False, data_dir=None):
        """Download the required dataset."""
        if skip_download:
            print("\nSkipping dataset download...")
            return True
            
        print("\nDownloading dataset...")
        
        # Use custom data directory if specified
        download_dir = data_dir if data_dir else self.data_dir
        
        try:
            # Run the download script
            cmd = [sys.executable, str(self.scripts_dir / "download_data.py")]
            if data_dir:
                cmd.extend(["--data-dir", str(download_dir)])
            
            subprocess.run(cmd, check=True, cwd=self.project_root)
            print("✓ Dataset downloaded successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Dataset download failed: {e}")
            return False
    
    def validate_setup(self):
        """Validate that the setup is complete and working."""
        print("\nValidating setup...")
        
        # Check if data directory exists and has content
        if not self.data_dir.exists():
            print("❌ Data directory not found")
            return False
        
        # Check for required files
        required_files = [
            "sr_dataset_gt.zip",
            "vision_final.zip"
        ]
        
        for file_name in required_files:
            file_path = self.data_dir / file_name
            if not file_path.exists():
                print(f"❌ Required file not found: {file_name}")
                return False
        
        print("✓ All required files found")
        
        # Test import of key modules
        try:
            import torch
            import h5py
            import cv2
            import numpy as np
            print("✓ Key dependencies can be imported")
        except ImportError as e:
            print(f"❌ Import error: {e}")
            return False
        
        # Test the download script
        try:
            subprocess.run([
                sys.executable, str(self.scripts_dir / "test_download.py")
            ], check=True, cwd=self.project_root, capture_output=True)
            print("✓ Download functionality validated")
        except subprocess.CalledProcessError:
            print("⚠️  Download functionality test failed")
        
        return True
    
    def create_directories(self):
        """Create necessary project directories."""
        print("\nCreating project directories...")
        
        directories = [
            "data",
            "logs",
            "models",
            "results",
            "scripts",
            "configs",
            "dataloader",
            "loss",
            "models",
            "utils"
        ]
        
        for dir_name in directories:
            dir_path = self.project_root / dir_name
            dir_path.mkdir(exist_ok=True)
            print(f"✓ {dir_name}/ directory ready")
    
    def print_next_steps(self):
        """Print instructions for next steps."""
        print("\n" + "=" * 60)
        print("🎉 Setup Complete!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Activate the conda environment:")
        print("   conda activate neuromorphic-vision-control")
        print("2. Review the configuration files in configs/")
        print("3. Start training with:")
        print("   python train_flow.py --config configs/train_flow.yml")
        print("4. Monitor training with MLflow:")
        print("   mlflow ui")
        print("5. Run evaluation with:")
        print("   python eval_flow.py <model_runid>")
        print("6. Test the control system:")
        print("   python examples/vision_to_control_demo.py --mode hover")
        print("\nFor more information, see:")
        print("- README.md - Project overview")
        print("- control/README.md - Control system documentation")
        print("- configs/ - Configuration files")
        print("=" * 60)
    
    def run_setup(self, args):
        """Run the complete setup process."""
        print("=" * 60)
        print("Neuromorphic Vision-to-Control Pipeline Setup")
        print("=" * 60)
        
        # Check Python version
        if not self.check_python_version():
            sys.exit(1)
        
        # Create directories
        self.create_directories()
        
        # Check GPU availability
        self.check_gpu_availability()
        
        # Install dependencies
        if not self.install_dependencies(
            use_conda=args.use_conda,
            env_name=args.env_name
        ):
            print("❌ Setup failed during dependency installation")
            sys.exit(1)
        
        # Download dataset
        if not self.download_dataset(
            skip_download=args.skip_download,
            data_dir=args.data_dir
        ):
            print("❌ Setup failed during dataset download")
            sys.exit(1)
        
        # Validate setup
        if not self.validate_setup():
            print("❌ Setup validation failed")
            sys.exit(1)
        
        # Print next steps
        self.print_next_steps()


def main():
    """Main function to handle command line arguments and run setup."""
    parser = argparse.ArgumentParser(
        description="Automated setup for the neuromorphic vision-to-control pipeline (alternative to manual setup)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup.py                           # Full automated setup with conda
  python setup.py --env-name my_env         # Custom environment name
  python setup.py --skip-download           # Skip dataset download
  python setup.py --data-dir ./my_data      # Custom data directory

Note: Manual setup is recommended for better control:
  conda env create -f env.yaml
  conda activate neuromorphic-vision-control
  python scripts/download_data.py
        """
    )
    
    parser.add_argument(
        "--use-conda",
        action="store_true",
        default=True,
        help="Use conda for environment setup (default: True, requires env.yaml)"
    )
    
    parser.add_argument(
        "--env-name",
        help="Custom conda environment name (default: from env.yaml)"
    )
    
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip dataset download"
    )
    
    parser.add_argument(
        "--data-dir",
        help="Custom data directory (default: data/)"
    )
    
    args = parser.parse_args()
    
    # Set conda as default
    if not args.use_conda:
        args.use_conda = True
    
    # Create setup instance and run
    setup = ProjectSetup()
    setup.run_setup(args)


if __name__ == "__main__":
    main()
