"""
Tests for data validation and integrity checks.

Tests cover:
- Dataset integrity validation
- Event data validation
- H5 file structure validation
- Data consistency checks
- File format validation
"""

import pytest
import torch
import numpy as np
import os
import tempfile
import shutil
import h5py
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from dataloader.h5 import H5Loader
from dataloader.encodings import events_to_channels, events_to_voxel
from dataloader.utils import validate_event_data, validate_tensor_data, validate_h5_file_structure


class TestEventDataValidation:
    """Test event data validation functionality."""
    
    def test_validate_event_data_valid(self, sample_event_data):
        """Test validation of valid event data."""
        assert validate_event_data(sample_event_data)
    
    def test_validate_event_data_invalid_lengths(self):
        """Test validation with mismatched array lengths."""
        invalid_data = {
            'x': np.array([1, 2, 3]),
            'y': np.array([1, 2]),  # Different length
            't': np.array([0.1, 0.2, 0.3]),
            'p': np.array([1, -1, 1])
        }
        
        assert not validate_event_data(invalid_data)
    
    def test_validate_event_data_missing_keys(self):
        """Test validation with missing required keys."""
        incomplete_data = {
            'x': np.array([1, 2, 3]),
            'y': np.array([1, 2, 3]),
            't': np.array([0.1, 0.2, 0.3])
            # Missing 'p' key
        }
        
        assert not validate_event_data(incomplete_data)
    
    def test_validate_event_data_invalid_types(self):
        """Test validation with invalid data types."""
        invalid_data = {
            'x': "not_an_array",  # Should be numpy array
            'y': np.array([1, 2, 3]),
            't': np.array([0.1, 0.2, 0.3]),
            'p': np.array([1, -1, 1])
        }
        
        assert not validate_event_data(invalid_data)
    
    def test_validate_event_data_empty_arrays(self):
        """Test validation with empty arrays."""
        empty_data = {
            'x': np.array([]),
            'y': np.array([]),
            't': np.array([]),
            'p': np.array([])
        }
        
        # Empty arrays should be valid
        assert validate_event_data(empty_data)
    
    def test_validate_event_data_coordinate_bounds(self):
        """Test validation with out-of-bounds coordinates."""
        # Test with negative coordinates
        negative_coords = {
            'x': np.array([-1, 0, 1]),
            'y': np.array([-1, 0, 1]),
            't': np.array([0.1, 0.2, 0.3]),
            'p': np.array([1, -1, 1])
        }
        
        # Should be valid (validation doesn't check bounds)
        assert validate_event_data(negative_coords)
    
    def test_validate_event_data_polarity_values(self):
        """Test validation with invalid polarity values."""
        invalid_polarity = {
            'x': np.array([1, 2, 3]),
            'y': np.array([1, 2, 3]),
            't': np.array([0.1, 0.2, 0.3]),
            'p': np.array([0, 1, 2])  # Invalid polarity values
        }
        
        # Should be valid (validation doesn't check polarity values)
        assert validate_event_data(invalid_polarity)


class TestTensorDataValidation:
    """Test tensor data validation functionality."""
    
    def test_validate_tensor_data_valid(self, sample_tensor_data):
        """Test validation of valid tensor data."""
        assert validate_tensor_data(sample_tensor_data)
    
    def test_validate_tensor_data_missing_keys(self):
        """Test validation with missing required keys."""
        incomplete_data = {
            'net_input': torch.randn(1, 2, 180, 180),
            'event_list': torch.randn(1, 100, 3)
            # Missing other required keys
        }
        
        assert not validate_tensor_data(incomplete_data)
    
    def test_validate_tensor_data_invalid_types(self):
        """Test validation with invalid data types."""
        invalid_data = {
            'net_input': "not_a_tensor",  # Should be tensor
            'event_list': torch.randn(1, 100, 3),
            'event_mask': torch.ones(1, 180, 180),
            'event_list_pol_mask': torch.randn(1, 100, 2)
        }
        
        assert not validate_tensor_data(invalid_data)
    
    def test_validate_tensor_data_batch_size_mismatch(self):
        """Test validation with mismatched batch sizes."""
        invalid_data = {
            'net_input': torch.randn(1, 2, 180, 180),  # Batch size 1
            'event_list': torch.randn(2, 100, 3),      # Batch size 2
            'event_mask': torch.ones(1, 180, 180),
            'event_list_pol_mask': torch.randn(1, 100, 2)
        }
        
        assert not validate_tensor_data(invalid_data)
    
    def test_validate_tensor_data_device_mismatch(self, device):
        """Test validation with device mismatch."""
        if device.type == 'cuda':
            invalid_data = {
                'net_input': torch.randn(1, 2, 180, 180, device='cpu'),
                'event_list': torch.randn(1, 100, 3, device=device),
                'event_mask': torch.ones(1, 180, 180, device=device),
                'event_list_pol_mask': torch.randn(1, 100, 2, device=device)
            }
            
            # Should be valid (validation doesn't check device consistency)
            assert validate_tensor_data(invalid_data)


class TestH5FileValidation:
    """Test H5 file structure validation."""
    
    def test_validate_h5_file_structure_valid(self, mock_h5_file):
        """Test validation of valid H5 file structure."""
        assert validate_h5_file_structure(mock_h5_file)
    
    def test_validate_h5_file_structure_invalid_path(self):
        """Test validation with non-existent file."""
        invalid_path = "/non/existent/file.h5"
        assert not validate_h5_file_structure(invalid_path)
    
    def test_validate_h5_file_structure_missing_datasets(self, temp_dir):
        """Test validation with missing required datasets."""
        invalid_file = os.path.join(temp_dir, "invalid.h5")
        
        with h5py.File(invalid_file, 'w') as f:
            # Missing required datasets
            f.create_dataset('other_data', data=np.array([1, 2, 3]))
        
        assert not validate_h5_file_structure(invalid_file)
    
    def test_validate_h5_file_structure_incomplete_datasets(self, temp_dir):
        """Test validation with incomplete dataset structure."""
        invalid_file = os.path.join(temp_dir, "incomplete.h5")
        
        with h5py.File(invalid_file, 'w') as f:
            # Create events group but missing sub-datasets
            events_group = f.create_group('events')
            events_group.create_dataset('x', data=np.array([1, 2, 3]))
            # Missing y, t, p datasets
        
        assert not validate_h5_file_structure(invalid_file)
    
    def test_validate_h5_file_structure_corrupted_file(self, temp_dir):
        """Test validation with corrupted file."""
        corrupted_file = os.path.join(temp_dir, "corrupted.h5")
        
        # Create a file that's not a valid H5 file
        with open(corrupted_file, 'w') as f:
            f.write("This is not an H5 file")
        
        assert not validate_h5_file_structure(corrupted_file)
    
    def test_validate_h5_file_structure_empty_file(self, temp_dir):
        """Test validation with empty H5 file."""
        empty_file = os.path.join(temp_dir, "empty.h5")
        
        with h5py.File(empty_file, 'w') as f:
            pass  # Empty file
        
        assert not validate_h5_file_structure(empty_file)


class TestDatasetIntegrityValidation:
    """Test dataset integrity validation."""
    
    def test_validate_dataset_integrity(self, sample_config, mock_h5_file):
        """Test complete dataset integrity validation."""
        from dataloader.utils import validate_dataset_integrity
        
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        
        # Mock H5Loader
        with patch('dataloader.h5.H5Loader') as mock_loader_class:
            mock_loader = Mock()
            mock_loader.files = [mock_h5_file]
            mock_loader_class.return_value = mock_loader
            
            # Test validation
            is_valid = validate_dataset_integrity(config)
            assert isinstance(is_valid, bool)
    
    def test_validate_dataset_consistency(self, sample_config, temp_dir):
        """Test dataset consistency validation."""
        from dataloader.utils import validate_dataset_consistency
        
        # Create multiple H5 files with consistent structure
        h5_files = []
        for i in range(3):
            h5_file = os.path.join(temp_dir, f"data_{i}.h5")
            with h5py.File(h5_file, 'w') as f:
                f.create_dataset('events/x', data=np.random.randint(0, 180, 100))
                f.create_dataset('events/y', data=np.random.randint(0, 180, 100))
                f.create_dataset('events/t', data=np.random.rand(100))
                f.create_dataset('events/p', data=np.random.choice([-1, 1], 100))
                f.attrs['sensor_size'] = [180, 180]
            h5_files.append(h5_file)
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir
        
        # Test consistency validation
        is_consistent = validate_dataset_consistency(config)
        assert isinstance(is_consistent, bool)
    
    def test_validate_dataset_consistency_inconsistent(self, sample_config, temp_dir):
        """Test dataset consistency validation with inconsistent files."""
        from dataloader.utils import validate_dataset_consistency
        
        # Create H5 files with inconsistent structure
        h5_file1 = os.path.join(temp_dir, "data_1.h5")
        with h5py.File(h5_file1, 'w') as f:
            f.create_dataset('events/x', data=np.random.randint(0, 180, 100))
            f.create_dataset('events/y', data=np.random.randint(0, 180, 100))
            f.create_dataset('events/t', data=np.random.rand(100))
            f.create_dataset('events/p', data=np.random.choice([-1, 1], 100))
            f.attrs['sensor_size'] = [180, 180]
        
        h5_file2 = os.path.join(temp_dir, "data_2.h5")
        with h5py.File(h5_file2, 'w') as f:
            f.create_dataset('events/x', data=np.random.randint(0, 180, 100))
            f.create_dataset('events/y', data=np.random.randint(0, 180, 100))
            f.create_dataset('events/t', data=np.random.rand(100))
            f.create_dataset('events/p', data=np.random.choice([-1, 1], 100))
            f.attrs['sensor_size'] = [240, 320]  # Different sensor size
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir
        
        # Test consistency validation
        is_consistent = validate_dataset_consistency(config)
        assert not is_consistent


class TestDataFormatValidation:
    """Test data format validation."""
    
    def test_validate_event_encoding(self, sample_event_data):
        """Test event encoding validation."""
        from dataloader.utils import validate_event_encoding
        
        # Test valid encoding
        sensor_size = (180, 240)
        channels = events_to_channels(sample_event_data, sensor_size=sensor_size)
        
        is_valid = validate_event_encoding(channels, sensor_size)
        assert is_valid
        
        # Test invalid encoding
        invalid_channels = np.random.rand(3, 100, 100)  # Wrong number of channels
        is_valid = validate_event_encoding(invalid_channels, sensor_size)
        assert not is_valid
    
    def test_validate_voxel_encoding(self, sample_event_data):
        """Test voxel encoding validation."""
        from dataloader.utils import validate_voxel_encoding
        
        # Test valid encoding
        sensor_size = (180, 240)
        num_bins = 10
        voxel = events_to_voxel(sample_event_data, sensor_size=sensor_size, num_bins=num_bins)
        
        is_valid = validate_voxel_encoding(voxel, sensor_size, num_bins)
        assert is_valid
        
        # Test invalid encoding
        invalid_voxel = np.random.rand(2, 5, 100, 100)  # Wrong number of bins
        is_valid = validate_voxel_encoding(invalid_voxel, sensor_size, num_bins)
        assert not is_valid
    
    def test_validate_tensor_format(self, device):
        """Test tensor format validation."""
        from dataloader.utils import validate_tensor_format
        
        # Test valid tensor
        valid_tensor = torch.randn(1, 2, 180, 180, device=device)
        is_valid = validate_tensor_format(valid_tensor, expected_shape=(1, 2, 180, 180))
        assert is_valid
        
        # Test invalid tensor shape
        invalid_tensor = torch.randn(1, 3, 180, 180, device=device)  # Wrong channels
        is_valid = validate_tensor_format(invalid_tensor, expected_shape=(1, 2, 180, 180))
        assert not is_valid
        
        # Test invalid tensor dtype
        invalid_tensor = torch.randn(1, 2, 180, 180, dtype=torch.int32, device=device)
        is_valid = validate_tensor_format(invalid_tensor, expected_dtype=torch.float32)
        assert not is_valid


class TestDataQualityValidation:
    """Test data quality validation."""
    
    def test_validate_data_quality(self, sample_event_data):
        """Test data quality validation."""
        from dataloader.utils import validate_data_quality
        
        # Test valid data quality
        is_valid = validate_data_quality(sample_event_data)
        assert isinstance(is_valid, bool)
        
        # Test with low quality data (too few events)
        low_quality_data = {
            'x': np.array([1]),
            'y': np.array([1]),
            't': np.array([0.1]),
            'p': np.array([1])
        }
        
        is_valid = validate_data_quality(low_quality_data, min_events=10)
        assert not is_valid
    
    def test_validate_temporal_consistency(self, sample_event_data):
        """Test temporal consistency validation."""
        from dataloader.utils import validate_temporal_consistency
        
        # Test valid temporal data
        is_valid = validate_temporal_consistency(sample_event_data)
        assert isinstance(is_valid, bool)
        
        # Test with invalid temporal data (decreasing timestamps)
        invalid_temporal_data = {
            'x': np.array([1, 2, 3]),
            'y': np.array([1, 2, 3]),
            't': np.array([0.3, 0.2, 0.1]),  # Decreasing timestamps
            'p': np.array([1, -1, 1])
        }
        
        is_valid = validate_temporal_consistency(invalid_temporal_data)
        assert not is_valid
    
    def test_validate_spatial_distribution(self, sample_event_data):
        """Test spatial distribution validation."""
        from dataloader.utils import validate_spatial_distribution
        
        # Test valid spatial distribution
        is_valid = validate_spatial_distribution(sample_event_data, sensor_size=(180, 240))
        assert isinstance(is_valid, bool)
        
        # Test with invalid spatial distribution (all events at same location)
        invalid_spatial_data = {
            'x': np.array([100, 100, 100]),  # All at same x
            'y': np.array([100, 100, 100]),  # All at same y
            't': np.array([0.1, 0.2, 0.3]),
            'p': np.array([1, -1, 1])
        }
        
        is_valid = validate_spatial_distribution(invalid_spatial_data, sensor_size=(180, 240))
        assert not is_valid


class TestDataValidationIntegration:
    """Integration tests for data validation."""
    
    def test_complete_data_validation_pipeline(self, sample_config, mock_h5_file):
        """Test complete data validation pipeline."""
        from dataloader.utils import run_complete_data_validation
        
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        
        # Mock H5Loader
        with patch('dataloader.h5.H5Loader') as mock_loader_class:
            mock_loader = Mock()
            mock_loader.files = [mock_h5_file]
            mock_loader_class.return_value = mock_loader
            
            # Run complete validation
            validation_results = run_complete_data_validation(config)
            
            # Check results structure
            assert isinstance(validation_results, dict)
            assert 'integrity' in validation_results
            assert 'consistency' in validation_results
            assert 'quality' in validation_results
            assert 'format' in validation_results
            
            # Check that all validations were run
            for key, result in validation_results.items():
                assert isinstance(result, bool)
    
    def test_data_validation_with_error_reporting(self, sample_config, temp_dir):
        """Test data validation with detailed error reporting."""
        from dataloader.utils import run_data_validation_with_errors
        
        # Create invalid H5 file
        invalid_file = os.path.join(temp_dir, "invalid.h5")
        with h5py.File(invalid_file, 'w') as f:
            f.create_dataset('wrong_structure', data=np.array([1, 2, 3]))
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir
        
        # Run validation with error reporting
        validation_results = run_data_validation_with_errors(config)
        
        # Check results structure
        assert isinstance(validation_results, dict)
        assert 'valid' in validation_results
        assert 'errors' in validation_results
        assert 'warnings' in validation_results
        
        # Check that errors were reported
        assert not validation_results['valid']
        assert len(validation_results['errors']) > 0
    
    def test_data_validation_performance(self, sample_config, temp_dir):
        """Test data validation performance."""
        from dataloader.utils import run_data_validation_performance_test
        import time
        
        # Create multiple H5 files for performance testing
        for i in range(10):
            h5_file = os.path.join(temp_dir, f"data_{i}.h5")
            with h5py.File(h5_file, 'w') as f:
                f.create_dataset('events/x', data=np.random.randint(0, 180, 1000))
                f.create_dataset('events/y', data=np.random.randint(0, 180, 1000))
                f.create_dataset('events/t', data=np.random.rand(1000))
                f.create_dataset('events/p', data=np.random.choice([-1, 1], 1000))
                f.attrs['sensor_size'] = [180, 180]
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir
        
        # Run performance test
        start_time = time.time()
        validation_results = run_data_validation_performance_test(config)
        validation_time = time.time() - start_time
        
        # Check that validation completed in reasonable time
        assert validation_time < 10.0  # Should complete in less than 10 seconds
        
        # Check results
        assert isinstance(validation_results, dict)
        assert 'validation_time' in validation_results
        assert 'files_processed' in validation_results
        assert validation_results['files_processed'] == 10


class TestDataValidationErrorHandling:
    """Test data validation error handling."""
    
    def test_validation_with_corrupted_files(self, sample_config, temp_dir):
        """Test validation with corrupted files."""
        from dataloader.utils import validate_dataset_integrity
        
        # Create corrupted file
        corrupted_file = os.path.join(temp_dir, "corrupted.h5")
        with open(corrupted_file, 'w') as f:
            f.write("This is not an H5 file")
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir
        
        # Validation should handle corrupted files gracefully
        is_valid = validate_dataset_integrity(config)
        assert not is_valid
    
    def test_validation_with_missing_files(self, sample_config, temp_dir):
        """Test validation with missing files."""
        from dataloader.utils import validate_dataset_integrity
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir  # Empty directory
        
        # Validation should handle missing files gracefully
        is_valid = validate_dataset_integrity(config)
        assert not is_valid
    
    def test_validation_with_permission_errors(self, sample_config, temp_dir):
        """Test validation with permission errors."""
        from dataloader.utils import validate_dataset_integrity
        
        # Create file with restricted permissions
        restricted_file = os.path.join(temp_dir, "restricted.h5")
        with h5py.File(restricted_file, 'w') as f:
            f.create_dataset('events/x', data=np.array([1, 2, 3]))
        
        # Change permissions to read-only
        os.chmod(restricted_file, 0o444)
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir
        
        try:
            # Validation should handle permission errors gracefully
            is_valid = validate_dataset_integrity(config)
            assert isinstance(is_valid, bool)
        finally:
            # Restore permissions for cleanup
            os.chmod(restricted_file, 0o644)
