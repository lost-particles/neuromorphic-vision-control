# Testing Guide for Neuromorphic Vision-to-Control Pipeline

This document provides comprehensive information about the test suite for the neuromorphic vision-to-control pipeline.

## Overview

The test suite is designed to ensure the reliability, correctness, and performance of the neuromorphic vision-to-control pipeline. It includes:

- **Unit Tests**: Test individual components in isolation
- **Integration Tests**: Test component interactions and full pipelines
- **Validation Tests**: Test data integrity and configuration validation
- **Benchmark Tests**: Test performance and scalability
- **Deployment Tests**: Test real-time deployment and hardware-specific functionality

## Test Structure

```
tests/
├── __init__.py                 # Test package initialization
├── conftest.py                 # Pytest fixtures and configuration
├── test_models.py              # Unit tests for SNN models and submodules
├── test_dataloader.py          # Unit tests for data loading and preprocessing
├── test_utils.py               # Unit tests for utility functions
├── test_training.py            # Integration tests for training pipeline
├── test_evaluation.py          # Integration tests for evaluation pipeline
├── test_deployment.py          # Tests for real-time deployment and hardware deployment
├── test_data_validation.py     # Test data validation and integrity checks
├── test_config.py              # Tests for configuration validation
└── test_benchmarks.py          # Performance and benchmark tests
```

## Quick Start

### Prerequisites

1. Install required dependencies:
   ```bash
   pip install pytest pytest-cov pytest-mock
   ```

2. Ensure the project is properly set up:
   ```bash
   python setup.py install
   ```

### Running Tests

#### Using the Test Runner Script

The easiest way to run tests is using the provided test runner:

```bash
# Check test environment
python run_tests.py --check-env

# Run all tests
python run_tests.py

# Run specific test types
python run_tests.py --type unit
python run_tests.py --type integration
python run_tests.py --type validation
python run_tests.py --type benchmark

# Run only fast tests (exclude slow benchmarks)
python run_tests.py --type fast

# Run a specific test file
python run_tests.py --type specific --test-file test_models.py

# Run with verbose output
python run_tests.py --verbose

# Run with coverage report
python run_tests.py --coverage

# List available test files
python run_tests.py --list-tests
```

#### Using pytest Directly

You can also run tests directly with pytest:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_models.py

# Run with verbose output
pytest tests/ -v

# Run with coverage
pytest tests/ --cov --cov-report=html

# Run only fast tests (exclude slow benchmarks)
pytest tests/ -m "not slow"

# Run only slow tests (benchmarks)
pytest tests/ -m "slow"
```

## Test Categories

### 1. Unit Tests

#### `test_models.py`
Tests the core SNN models and spiking neuron submodules:
- `ConvLIF` and `ConvLoihiLIF` neuron models
- `SpikingRec4ptNet` and `LoihiRec4ptNet` models
- State management and reset functionality
- Quantization and Loihi-specific features

#### `test_dataloader.py`
Tests data loading and preprocessing:
- `H5Loader` functionality
- Event encoding and channel conversion
- Data augmentation and preprocessing
- Custom collation functions

#### `test_utils.py`
Tests utility functions:
- Quantization utilities
- Homography operations
- Visualization tools
- MLflow integration
- General utility functions

### 2. Integration Tests

#### `test_training.py`
Tests the complete training pipeline:
- Model initialization and configuration
- Data loader setup
- Training loop execution
- Loss computation and optimization
- MLflow integration

#### `test_evaluation.py`
Tests the evaluation pipeline:
- Model loading from MLflow runs
- Evaluation criteria setup
- Inference execution
- Metric computation
- Visualization and result storage

#### `test_deployment.py`
Tests deployment functionality:
- Real-time inference engine
- Hardware-specific deployment
- Performance benchmarking
- Event source simulation
- Deployment package creation

### 3. Validation Tests

#### `test_data_validation.py`
Tests data integrity and validation:
- Event data validation
- H5 file structure validation
- Dataset consistency checks
- Data format validation
- Quality assurance

#### `test_config.py`
Tests configuration validation:
- YAML configuration parsing
- Parameter type checking
- Required field validation
- Configuration merging
- Default value handling

### 4. Benchmark Tests

#### `test_benchmarks.py`
Tests performance and scalability:
- Model performance benchmarks
- Memory usage benchmarks
- Training speed benchmarks
- Inference speed benchmarks
- Hardware-specific benchmarks
- Scalability tests

## Test Fixtures

The test suite uses several pytest fixtures defined in `conftest.py`:

- `device`: PyTorch device (CPU or GPU)
- `sample_config`: Sample configuration dictionary
- `sample_event_data`: Sample event data for testing
- `sample_tensor_data`: Sample tensor data for testing
- `mock_h5_file`: Mock H5 file for testing
- `temp_dir`: Temporary directory for test files
- `performance_thresholds`: Performance thresholds for benchmarks

## Performance Thresholds

The benchmark tests use the following performance thresholds:

- **Inference Time**: < 10ms for individual layers, < 20ms for full models
- **FPS**: > 100 FPS for individual layers, > 50 FPS for full models
- **Memory Usage**: < 100MB for individual layers, < 500MB for full models
- **Training Speed**: < 1 second per training step
- **Batch Processing**: Linear scaling with batch size

## Mocking and Test Isolation

The test suite uses extensive mocking to ensure test isolation:

- **MLflow**: Mocked to avoid external dependencies
- **H5 Files**: Mocked for data loading tests
- **Hardware**: Mocked for hardware-specific tests
- **External APIs**: Mocked to avoid network dependencies

## Continuous Integration

The test suite is designed to work with CI/CD pipelines:

1. **Fast Tests**: Run on every commit (unit and integration tests)
2. **Slow Tests**: Run on pull requests and releases (benchmark tests)
3. **Coverage**: Generate coverage reports for code quality
4. **Multiple Environments**: Test on different Python versions and platforms

## Debugging Tests

### Running Individual Tests

```bash
# Run a specific test function
pytest tests/test_models.py::TestConvLIF::test_conv_lif_forward_pass -v

# Run tests matching a pattern
pytest tests/test_models.py -k "conv_lif" -v

# Run tests with debugging output
pytest tests/test_models.py -v -s
```

### Test Debugging Tips

1. **Use `-v` flag**: For verbose output showing which tests are running
2. **Use `-s` flag**: To see print statements and other output
3. **Use `--pdb` flag**: To drop into debugger on failures
4. **Use `--tb=short` flag**: For shorter traceback output
5. **Use `--tb=long` flag**: For detailed traceback output

### Common Issues

1. **Import Errors**: Ensure the project is properly installed
2. **Device Errors**: Check CUDA availability and device configuration
3. **Memory Errors**: Reduce batch sizes or use CPU for testing
4. **Timeout Errors**: Increase timeout for slow tests

## Adding New Tests

When adding new tests:

1. **Follow Naming Conventions**: Use descriptive test names
2. **Use Appropriate Fixtures**: Leverage existing fixtures when possible
3. **Mock External Dependencies**: Ensure tests are isolated
4. **Add Documentation**: Document complex test logic
5. **Consider Performance**: Use appropriate test categories (unit/integration/benchmark)

### Example Test Structure

```python
def test_new_functionality(self, sample_config, device):
    """Test description of what this test does."""
    # Arrange
    model = create_test_model(sample_config, device)
    input_data = create_test_input(device)
    
    # Act
    result = model(input_data)
    
    # Assert
    assert result is not None
    assert result.shape == expected_shape
    assert result.device == device
```

## Test Coverage

The test suite aims for high code coverage:

- **Unit Tests**: > 90% coverage for core modules
- **Integration Tests**: > 80% coverage for pipeline components
- **Validation Tests**: > 95% coverage for validation functions
- **Benchmark Tests**: Cover all performance-critical paths

To generate coverage reports:

```bash
# Generate HTML coverage report
pytest tests/ --cov --cov-report=html

# Generate terminal coverage report
pytest tests/ --cov --cov-report=term

# Generate coverage report for specific modules
pytest tests/ --cov=models --cov=dataloader --cov=utils
```

## Performance Testing

The benchmark tests are marked with `@pytest.mark.slow` and can be run separately:

```bash
# Run only benchmark tests
pytest tests/test_benchmarks.py -m slow

# Run all tests except benchmarks
pytest tests/ -m "not slow"
```

## Hardware-Specific Testing

The test suite includes hardware-specific tests:

- **CPU Tests**: Test CPU performance and compatibility
- **GPU Tests**: Test CUDA performance and memory usage
- **Jetson Nano Tests**: Test embedded hardware compatibility
- **Loihi Tests**: Test neuromorphic hardware compatibility

## Troubleshooting

### Common Test Failures

1. **Assertion Errors**: Check expected vs actual values
2. **Timeout Errors**: Increase timeout or optimize test performance
3. **Memory Errors**: Reduce test data size or use CPU
4. **Import Errors**: Check module paths and dependencies
5. **Device Errors**: Verify device availability and configuration

### Getting Help

If you encounter issues with the test suite:

1. Check the test output for specific error messages
2. Run tests with verbose output (`-v` flag)
3. Check the test environment setup
4. Verify all dependencies are installed
5. Check the project documentation

## Contributing

When contributing to the test suite:

1. **Follow Existing Patterns**: Use similar test structure and naming
2. **Add Appropriate Tests**: Cover new functionality with tests
3. **Update Documentation**: Update this guide when adding new test categories
4. **Maintain Performance**: Ensure tests run efficiently
5. **Test on Multiple Platforms**: Verify tests work on different systems

## Conclusion

The test suite provides comprehensive coverage of the neuromorphic vision-to-control pipeline, ensuring reliability, correctness, and performance. By following this guide, you can effectively run, debug, and extend the test suite to maintain high code quality and system reliability.
