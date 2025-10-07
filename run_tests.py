#!/usr/bin/env python3
"""
Test runner script for the neuromorphic vision-to-control pipeline.

This script provides an easy way to run all tests or specific test categories.
"""

import os
import sys
import argparse
import subprocess
import time
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        end_time = time.time()
        
        print(f"✅ {description} completed successfully in {end_time - start_time:.2f} seconds")
        
        if result.stdout:
            print("\nOutput:")
            print(result.stdout)
        
        return True
        
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        
        print(f"❌ {description} failed after {end_time - start_time:.2f} seconds")
        print(f"Return code: {e.returncode}")
        
        if e.stdout:
            print("\nStdout:")
            print(e.stdout)
        
        if e.stderr:
            print("\nStderr:")
            print(e.stderr)
        
        return False

def run_unit_tests(verbose=False, coverage=False):
    """Run unit tests."""
    cmd = ["python", "-m", "pytest", "tests/test_models.py", "tests/test_dataloader.py", "tests/test_utils.py"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=models", "--cov=dataloader", "--cov=utils", "--cov-report=html", "--cov-report=term"])
    
    return run_command(cmd, "Unit Tests")

def run_integration_tests(verbose=False, coverage=False):
    """Run integration tests."""
    cmd = ["python", "-m", "pytest", "tests/test_training.py", "tests/test_evaluation.py", "tests/test_deployment.py"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=train_flow", "--cov=eval_flow", "--cov=scripts", "--cov-report=html", "--cov-report=term"])
    
    return run_command(cmd, "Integration Tests")

def run_validation_tests(verbose=False, coverage=False):
    """Run validation tests."""
    cmd = ["python", "-m", "pytest", "tests/test_data_validation.py", "tests/test_config.py"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=configs", "--cov-report=html", "--cov-report=term"])
    
    return run_command(cmd, "Validation Tests")

def run_benchmark_tests(verbose=False, coverage=False):
    """Run benchmark tests."""
    cmd = ["python", "-m", "pytest", "tests/test_benchmarks.py", "-m", "slow"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=scripts", "--cov-report=html", "--cov-report=term"])
    
    return run_command(cmd, "Benchmark Tests")

def run_all_tests(verbose=False, coverage=False):
    """Run all tests."""
    cmd = ["python", "-m", "pytest", "tests/"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov", "--cov-report=html", "--cov-report=term"])
    
    return run_command(cmd, "All Tests")

def run_specific_test(test_file, verbose=False):
    """Run a specific test file."""
    cmd = ["python", "-m", "pytest", f"tests/{test_file}"]
    
    if verbose:
        cmd.append("-v")
    
    return run_command(cmd, f"Specific Test: {test_file}")

def run_fast_tests(verbose=False):
    """Run only fast tests (exclude slow benchmarks)."""
    cmd = ["python", "-m", "pytest", "tests/", "-m", "not slow"]
    
    if verbose:
        cmd.append("-v")
    
    return run_command(cmd, "Fast Tests Only")

def check_test_environment():
    """Check if the test environment is properly set up."""
    print("Checking test environment...")
    
    # Check if pytest is available
    try:
        subprocess.run(["python", "-m", "pytest", "--version"], check=True, capture_output=True)
        print("✅ pytest is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ pytest is not available. Please install it with: pip install pytest")
        return False
    
    # Check if test directory exists
    if not os.path.exists("tests"):
        print("❌ tests directory not found")
        return False
    print("✅ tests directory exists")
    
    # Check if test files exist
    test_files = [
        "tests/test_models.py",
        "tests/test_dataloader.py", 
        "tests/test_utils.py",
        "tests/test_training.py",
        "tests/test_evaluation.py",
        "tests/test_deployment.py",
        "tests/test_data_validation.py",
        "tests/test_config.py",
        "tests/test_benchmarks.py"
    ]
    
    missing_files = []
    for test_file in test_files:
        if not os.path.exists(test_file):
            missing_files.append(test_file)
    
    if missing_files:
        print(f"❌ Missing test files: {missing_files}")
        return False
    print("✅ All test files exist")
    
    # Check if main modules exist
    main_modules = [
        "models",
        "dataloader", 
        "utils",
        "configs",
        "train_flow.py",
        "eval_flow.py"
    ]
    
    missing_modules = []
    for module in main_modules:
        if not os.path.exists(module):
            missing_modules.append(module)
    
    if missing_modules:
        print(f"❌ Missing main modules: {missing_modules}")
        return False
    print("✅ All main modules exist")
    
    print("✅ Test environment is properly set up")
    return True

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Test runner for neuromorphic vision-to-control pipeline")
    
    parser.add_argument("--type", choices=["unit", "integration", "validation", "benchmark", "all", "fast", "specific"], 
                       default="all", help="Type of tests to run")
    
    parser.add_argument("--test-file", help="Specific test file to run (only used with --type specific)")
    
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    parser.add_argument("--coverage", "-c", action="store_true", help="Generate coverage report")
    
    parser.add_argument("--check-env", action="store_true", help="Check test environment setup")
    
    parser.add_argument("--list-tests", action="store_true", help="List available test files")
    
    args = parser.parse_args()
    
    # Check environment if requested
    if args.check_env:
        if not check_test_environment():
            sys.exit(1)
        return
    
    # List tests if requested
    if args.list_tests:
        print("Available test files:")
        test_files = [
            "test_models.py - Unit tests for SNN models and submodules",
            "test_dataloader.py - Unit tests for data loading and preprocessing", 
            "test_utils.py - Unit tests for utility functions",
            "test_training.py - Integration tests for training pipeline",
            "test_evaluation.py - Integration tests for evaluation pipeline",
            "test_deployment.py - Tests for real-time deployment and hardware deployment",
            "test_data_validation.py - Test data validation and integrity checks",
            "test_config.py - Tests for configuration validation",
            "test_benchmarks.py - Performance and benchmark tests"
        ]
        
        for test_file in test_files:
            print(f"  - {test_file}")
        return
    
    # Check environment before running tests
    if not check_test_environment():
        print("\n❌ Test environment check failed. Please fix the issues above before running tests.")
        sys.exit(1)
    
    # Run tests based on type
    success = True
    
    if args.type == "unit":
        success = run_unit_tests(args.verbose, args.coverage)
    elif args.type == "integration":
        success = run_integration_tests(args.verbose, args.coverage)
    elif args.type == "validation":
        success = run_validation_tests(args.verbose, args.coverage)
    elif args.type == "benchmark":
        success = run_benchmark_tests(args.verbose, args.coverage)
    elif args.type == "fast":
        success = run_fast_tests(args.verbose)
    elif args.type == "specific":
        if not args.test_file:
            print("❌ --test-file is required when using --type specific")
            sys.exit(1)
        success = run_specific_test(args.test_file, args.verbose)
    else:  # all
        success = run_all_tests(args.verbose, args.coverage)
    
    # Print summary
    print(f"\n{'='*60}")
    if success:
        print("✅ All tests completed successfully!")
    else:
        print("❌ Some tests failed!")
    print(f"{'='*60}")
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
