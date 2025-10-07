"""
Unit tests for data loading and preprocessing components.

Tests cover:
- H5 data loader functionality
- Event encoding methods
- Data augmentation
- Cache system
- Data validation
"""

import pytest
import torch
import numpy as np
import h5py
import os
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from dataloader.h5 import H5Loader
from dataloader.encodings import events_to_channels, events_to_voxel
from dataloader.cache import CacheDataset
from dataloader.utils import ProgressBar


class TestH5Loader:
    """Test H5Loader data loading functionality."""
    
    def test_h5_loader_initialization(self, sample_config, mock_h5_file):
        """Test H5Loader initialization with valid configuration."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        
        loader = H5Loader(config)
        
        assert loader.batch_size == config["loader"]["batch_size"]
        assert loader.resolution == config["loader"]["resolution"]
        assert len(loader.files) > 0
        assert mock_h5_file in loader.files
    
    def test_h5_loader_file_discovery(self, sample_config, temp_dir):
        """Test H5Loader file discovery in directory structure."""
        # Create nested directory structure with H5 files
        subdir1 = os.path.join(temp_dir, "subdir1")
        subdir2 = os.path.join(temp_dir, "subdir2")
        os.makedirs(subdir1)
        os.makedirs(subdir2)
        
        # Create H5 files in different directories
        h5_file1 = os.path.join(subdir1, "data1.h5")
        h5_file2 = os.path.join(subdir2, "data2.h5")
        txt_file = os.path.join(temp_dir, "readme.txt")  # Should be ignored
        
        with h5py.File(h5_file1, 'w') as f:
            f.create_dataset('events/x', data=np.array([1, 2, 3]))
        with h5py.File(h5_file2, 'w') as f:
            f.create_dataset('events/x', data=np.array([4, 5, 6]))
        with open(txt_file, 'w') as f:
            f.write("This should be ignored")
        
        config = sample_config.copy()
        config["data"]["path"] = temp_dir
        
        loader = H5Loader(config)
        
        # Should find both H5 files but ignore txt file
        assert len(loader.files) == 2
        assert h5_file1 in loader.files
        assert h5_file2 in loader.files
        assert txt_file not in loader.files
    
    def test_h5_loader_shuffle(self, sample_config, mock_h5_file):
        """Test H5Loader file shuffling."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        
        # Create multiple files for shuffling
        h5_files = []
        for i in range(5):
            h5_file = os.path.join(os.path.dirname(mock_h5_file), f"data_{i}.h5")
            with h5py.File(h5_file, 'w') as f:
                f.create_dataset('events/x', data=np.array([i]))
            h5_files.append(h5_file)
        
        loader = H5Loader(config, shuffle=True)
        original_order = loader.files.copy()
        
        # Shuffle again
        loader.shuffle()
        shuffled_order = loader.files
        
        # Orders should be different (with high probability)
        assert original_order != shuffled_order
        assert set(original_order) == set(shuffled_order)  # Same files
    
    def test_h5_loader_batch_processing(self, sample_config, mock_h5_file):
        """Test H5Loader batch processing functionality."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["batch_size"] = 2
        
        loader = H5Loader(config)
        
        # Mock the data loading process
        with patch.object(loader, '_load_sequence_data') as mock_load:
            mock_load.return_value = {
                'net_input': torch.randn(1, 2, 180, 180),
                'event_list': torch.randn(1, 100, 3),
                'event_mask': torch.ones(1, 180, 180),
                'event_list_pol_mask': torch.randn(1, 100, 2)
            }
            
            # Test custom collate function
            batch_data = [mock_load.return_value for _ in range(2)]
            collated = loader.custom_collate(batch_data)
            
            # Check that batch dimensions are correct
            assert collated['net_input'].shape[0] == 2
            assert collated['event_list'].shape[0] == 2
            assert collated['event_mask'].shape[0] == 2
            assert collated['event_list_pol_mask'].shape[0] == 2
    
    def test_h5_loader_undistortion(self, sample_config, mock_h5_file):
        """Test H5Loader undistortion functionality."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["distortion"]["undistort"] = True
        
        loader = H5Loader(config)
        
        # Check that undistortion table is created
        assert hasattr(loader, 'undistortion_table')
        assert loader.undistortion_table is not None
    
    def test_h5_loader_cache_functionality(self, sample_config, mock_h5_file, temp_dir):
        """Test H5Loader cache functionality."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["data"]["cache"] = True
        config["data"]["cache_suffix"] = "_test"
        
        cache_dir = os.path.join(temp_dir, "cache")
        os.makedirs(cache_dir)
        
        with patch('dataloader.cache.CacheDataset') as mock_cache:
            mock_cache.return_value = Mock()
            loader = H5Loader(config, path_cache=cache_dir)
            
            # Cache should be initialized
            mock_cache.assert_called_once()
    
    def test_h5_loader_data_validation(self, sample_config, mock_h5_file):
        """Test H5Loader data validation."""
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        
        loader = H5Loader(config)
        
        # Test with valid H5 file
        assert loader._validate_h5_file(mock_h5_file)
        
        # Test with invalid file
        invalid_file = os.path.join(os.path.dirname(mock_h5_file), "invalid.h5")
        with h5py.File(invalid_file, 'w') as f:
            # Missing required datasets
            f.create_dataset('other_data', data=np.array([1, 2, 3]))
        
        assert not loader._validate_h5_file(invalid_file)
    
    def test_h5_loader_error_handling(self, sample_config):
        """Test H5Loader error handling for invalid configurations."""
        # Test with non-existent path
        config = sample_config.copy()
        config["data"]["path"] = "/non/existent/path"
        
        with pytest.raises((FileNotFoundError, OSError)):
            H5Loader(config)
        
        # Test with invalid batch size
        config = sample_config.copy()
        config["data"]["path"] = "/tmp"  # Valid path
        config["loader"]["batch_size"] = 0  # Invalid batch size
        
        with pytest.raises(ValueError):
            H5Loader(config)


class TestEventEncodings:
    """Test event encoding methods."""
    
    def test_events_to_channels(self, sample_event_data):
        """Test events_to_channels encoding."""
        sensor_size = (180, 240)
        
        channels = events_to_channels(
            sample_event_data,
            sensor_size=sensor_size
        )
        
        # Check output shape
        assert channels.shape == (2, sensor_size[0], sensor_size[1])
        assert channels.dtype == np.float32
        
        # Check that positive and negative events are in separate channels
        pos_events = channels[0]
        neg_events = channels[1]
        
        # Should have some non-zero values
        assert np.any(pos_events > 0)
        assert np.any(neg_events > 0)
    
    def test_events_to_voxel(self, sample_event_data):
        """Test events_to_voxel encoding."""
        sensor_size = (180, 240)
        num_bins = 10
        
        voxel = events_to_voxel(
            sample_event_data,
            sensor_size=sensor_size,
            num_bins=num_bins
        )
        
        # Check output shape
        assert voxel.shape == (2, num_bins, sensor_size[0], sensor_size[1])
        assert voxel.dtype == np.float32
        
        # Check that values are non-negative
        assert np.all(voxel >= 0)
    
    def test_events_to_channels_edge_cases(self):
        """Test events_to_channels with edge cases."""
        sensor_size = (10, 10)
        
        # Test with empty events
        empty_events = {
            'x': np.array([]),
            'y': np.array([]),
            't': np.array([]),
            'p': np.array([])
        }
        
        channels = events_to_channels(empty_events, sensor_size=sensor_size)
        assert channels.shape == (2, sensor_size[0], sensor_size[1])
        assert np.all(channels == 0)
        
        # Test with events outside sensor bounds
        out_of_bounds_events = {
            'x': np.array([1000, -1000]),  # Outside bounds
            'y': np.array([1000, -1000]),  # Outside bounds
            't': np.array([0.0, 0.1]),
            'p': np.array([1, -1])
        }
        
        channels = events_to_channels(out_of_bounds_events, sensor_size=sensor_size)
        assert channels.shape == (2, sensor_size[0], sensor_size[1])
        assert np.all(channels == 0)  # Should be zero for out-of-bounds events
    
    def test_events_to_voxel_temporal_binning(self, sample_event_data):
        """Test events_to_voxel temporal binning."""
        sensor_size = (180, 240)
        num_bins = 5
        
        # Create events with specific timestamps
        events = {
            'x': np.array([50, 100, 150]),
            'y': np.array([30, 80, 130]),
            't': np.array([0.0, 0.2, 0.4]),  # Spread across time
            'p': np.array([1, -1, 1])
        }
        
        voxel = events_to_voxel(
            events,
            sensor_size=sensor_size,
            num_bins=num_bins
        )
        
        # Check that events are distributed across temporal bins
        assert voxel.shape == (2, num_bins, sensor_size[0], sensor_size[1])
        
        # Should have non-zero values in different bins
        pos_voxel = voxel[0]  # Positive events
        neg_voxel = voxel[1]  # Negative events
        
        assert np.any(pos_voxel > 0)
        assert np.any(neg_voxel > 0)


class TestCacheDataset:
    """Test CacheDataset functionality."""
    
    def test_cache_dataset_initialization(self, sample_config, temp_dir):
        """Test CacheDataset initialization."""
        cache = CacheDataset(sample_config, temp_dir)
        
        assert cache.cache_dir == temp_dir
        assert cache.config == sample_config
    
    def test_cache_dataset_save_load(self, sample_config, temp_dir):
        """Test CacheDataset save and load functionality."""
        cache = CacheDataset(sample_config, temp_dir)
        
        # Create sample data
        sample_data = {
            'net_input': torch.randn(1, 2, 180, 180),
            'event_list': torch.randn(1, 100, 3),
            'event_mask': torch.ones(1, 180, 180)
        }
        
        # Save data
        cache_key = "test_sequence_001"
        cache.save_data(cache_key, sample_data)
        
        # Load data
        loaded_data = cache.load_data(cache_key)
        
        # Check that loaded data matches original
        for key in sample_data:
            assert torch.allclose(sample_data[key], loaded_data[key])
    
    def test_cache_dataset_exists(self, sample_config, temp_dir):
        """Test CacheDataset existence checking."""
        cache = CacheDataset(sample_config, temp_dir)
        
        # Initially should not exist
        assert not cache.exists("nonexistent_key")
        
        # Save data and check existence
        sample_data = {'test': torch.randn(1, 2, 3)}
        cache.save_data("test_key", sample_data)
        assert cache.exists("test_key")
    
    def test_cache_dataset_cleanup(self, sample_config, temp_dir):
        """Test CacheDataset cleanup functionality."""
        cache = CacheDataset(sample_config, temp_dir)
        
        # Save some data
        for i in range(5):
            sample_data = {'test': torch.randn(1, 2, 3)}
            cache.save_data(f"key_{i}", sample_data)
        
        # Cleanup old data
        cache.cleanup(max_age_days=0)  # Remove all data
        
        # All data should be removed
        for i in range(5):
            assert not cache.exists(f"key_{i}")


class TestProgressBar:
    """Test ProgressBar utility."""
    
    def test_progress_bar_initialization(self):
        """Test ProgressBar initialization."""
        bar = ProgressBar(total=100, desc="Test")
        
        assert bar.total == 100
        assert bar.desc == "Test"
        assert bar.n == 0
    
    def test_progress_bar_update(self):
        """Test ProgressBar update functionality."""
        bar = ProgressBar(total=10, desc="Test")
        
        # Update progress
        for i in range(5):
            bar.update(1)
            assert bar.n == i + 1
        
        # Should not exceed total
        bar.update(10)  # Try to update beyond total
        assert bar.n == 10  # Should be capped at total
    
    def test_progress_bar_finish(self):
        """Test ProgressBar finish functionality."""
        bar = ProgressBar(total=10, desc="Test")
        
        bar.update(5)
        bar.finish()
        
        assert bar.n == 10  # Should be set to total


class TestDataValidation:
    """Test data validation functionality."""
    
    def test_validate_event_data(self, sample_event_data):
        """Test event data validation."""
        from dataloader.utils import validate_event_data
        
        # Valid data should pass
        assert validate_event_data(sample_event_data)
        
        # Invalid data should fail
        invalid_data = {
            'x': np.array([1, 2, 3]),
            'y': np.array([1, 2]),  # Different length
            't': np.array([0.1, 0.2, 0.3]),
            'p': np.array([1, -1, 1])
        }
        
        assert not validate_event_data(invalid_data)
    
    def test_validate_tensor_data(self, sample_tensor_data):
        """Test tensor data validation."""
        from dataloader.utils import validate_tensor_data
        
        # Valid data should pass
        assert validate_tensor_data(sample_tensor_data)
        
        # Invalid data should fail
        invalid_data = sample_tensor_data.copy()
        invalid_data['net_input'] = torch.randn(2, 2, 180, 180)  # Wrong batch size
        
        assert not validate_tensor_data(invalid_data)
    
    def test_validate_h5_file_structure(self, mock_h5_file):
        """Test H5 file structure validation."""
        from dataloader.utils import validate_h5_file_structure
        
        # Valid file should pass
        assert validate_h5_file_structure(mock_h5_file)
        
        # Invalid file should fail
        invalid_file = mock_h5_file.replace('.h5', '_invalid.h5')
        with h5py.File(invalid_file, 'w') as f:
            f.create_dataset('wrong_structure', data=np.array([1, 2, 3]))
        
        assert not validate_h5_file_structure(invalid_file)


class TestDataAugmentation:
    """Test data augmentation functionality."""
    
    def test_horizontal_flip_augmentation(self, sample_tensor_data):
        """Test horizontal flip augmentation."""
        from dataloader.utils import apply_horizontal_flip
        
        original = sample_tensor_data['net_input'].clone()
        augmented = apply_horizontal_flip(sample_tensor_data)
        
        # Check that horizontal flip was applied
        assert not torch.equal(original, augmented['net_input'])
        
        # Check that flip is consistent
        flipped_twice = apply_horizontal_flip(augmented)
        assert torch.allclose(original, flipped_twice['net_input'])
    
    def test_vertical_flip_augmentation(self, sample_tensor_data):
        """Test vertical flip augmentation."""
        from dataloader.utils import apply_vertical_flip
        
        original = sample_tensor_data['net_input'].clone()
        augmented = apply_vertical_flip(sample_tensor_data)
        
        # Check that vertical flip was applied
        assert not torch.equal(original, augmented['net_input'])
        
        # Check that flip is consistent
        flipped_twice = apply_vertical_flip(augmented)
        assert torch.allclose(original, flipped_twice['net_input'])
    
    def test_polarity_flip_augmentation(self, sample_tensor_data):
        """Test polarity flip augmentation."""
        from dataloader.utils import apply_polarity_flip
        
        original = sample_tensor_data['net_input'].clone()
        augmented = apply_polarity_flip(sample_tensor_data)
        
        # Check that polarity channels are swapped
        assert torch.equal(original[0, 0], augmented['net_input'][0, 1])
        assert torch.equal(original[0, 1], augmented['net_input'][0, 0])
    
    def test_augmentation_probability(self, sample_tensor_data):
        """Test augmentation with probability control."""
        from dataloader.utils import apply_augmentation
        
        # Test with probability 0 (no augmentation)
        augmented = apply_augmentation(sample_tensor_data, prob=0.0)
        assert torch.equal(sample_tensor_data['net_input'], augmented['net_input'])
        
        # Test with probability 1 (always augment)
        augmented = apply_augmentation(sample_tensor_data, prob=1.0)
        # Should be different (with high probability)
        assert not torch.equal(sample_tensor_data['net_input'], augmented['net_input'])


class TestDataLoaderIntegration:
    """Test H5Loader integration with other components."""
    
    def test_dataloader_with_model(self, sample_config, mock_h5_file, device):
        """Test H5Loader integration with model."""
        from models.model import SpikingRec4ptNet
        
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["batch_size"] = 1
        
        # Create loader and model
        loader = H5Loader(config)
        model = SpikingRec4ptNet(
            kwargs=config["model"],
            crop=config["data"]["crop"],
            num_bins=2
        ).to(device)
        
        # Mock data loading
        with patch.object(loader, '_load_sequence_data') as mock_load:
            mock_load.return_value = {
                'net_input': torch.randn(1, 2, 180, 180, device=device),
                'event_list': torch.randn(1, 100, 3, device=device),
                'event_mask': torch.ones(1, 180, 180, device=device),
                'event_list_pol_mask': torch.randn(1, 100, 2, device=device)
            }
            
            # Test data loading and model forward pass
            batch_data = loader.custom_collate([mock_load.return_value])
            
            with torch.no_grad():
                output = model(batch_data['net_input'])
            
            # Should produce valid output
            assert 'flow_vectors' in output
            assert output['flow_vectors'].shape == (1, 8, 1, 1)
    
    def test_dataloader_performance(self, sample_config, mock_h5_file):
        """Test H5Loader performance characteristics."""
        import time
        
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["batch_size"] = 4
        
        loader = H5Loader(config)
        
        # Mock data loading with timing
        with patch.object(loader, '_load_sequence_data') as mock_load:
            mock_load.return_value = {
                'net_input': torch.randn(1, 2, 180, 180),
                'event_list': torch.randn(1, 100, 3),
                'event_mask': torch.ones(1, 180, 180),
                'event_list_pol_mask': torch.randn(1, 100, 2)
            }
            
            # Time data loading
            start_time = time.time()
            batch_data = loader.custom_collate([mock_load.return_value for _ in range(4)])
            load_time = time.time() - start_time
            
            # Should be reasonably fast
            assert load_time < 1.0  # Should load in less than 1 second
    
    def test_dataloader_memory_usage(self, sample_config, mock_h5_file):
        """Test H5Loader memory usage."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / (1024**2)  # MB
        
        config = sample_config.copy()
        config["data"]["path"] = os.path.dirname(mock_h5_file)
        config["loader"]["batch_size"] = 8
        
        loader = H5Loader(config)
        
        # Mock data loading
        with patch.object(loader, '_load_sequence_data') as mock_load:
            mock_load.return_value = {
                'net_input': torch.randn(1, 2, 180, 180),
                'event_list': torch.randn(1, 100, 3),
                'event_mask': torch.ones(1, 180, 180),
                'event_list_pol_mask': torch.randn(1, 100, 2)
            }
            
            # Load multiple batches
            for _ in range(10):
                batch_data = loader.custom_collate([mock_load.return_value for _ in range(8)])
                del batch_data  # Explicit cleanup
        
        final_memory = process.memory_info().rss / (1024**2)  # MB
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable
        assert memory_increase < 100  # Should not increase by more than 100MB
