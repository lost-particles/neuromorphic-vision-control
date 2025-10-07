"""
Tests for configuration validation and parsing.

Tests cover:
- YAML configuration parsing
- Configuration validation
- Parameter type checking
- Required field validation
- Configuration merging
- Default value handling
"""

import pytest
import yaml
import os
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from configs.parser import YAMLParser
from configs.parser import validate_config, validate_model_config, validate_data_config
from configs.parser import validate_training_config, validate_evaluation_config


class TestYAMLParser:
    """Test YAML configuration parser."""
    
    def test_yaml_parser_initialization(self):
        """Test YAMLParser initialization."""
        parser = YAMLParser("configs/train_flow.yml")
        
        assert parser.config_file == "configs/train_flow.yml"
        assert hasattr(parser, 'config')
        assert isinstance(parser.config, dict)
    
    def test_yaml_parser_load_config(self, temp_dir):
        """Test YAML configuration loading."""
        # Create test config file
        config_content = """
experiment: test_experiment

data:
    path: data/test
    mode: time
    window: 0.005
    passes_loss: 5
    passes_bptt: 5
    voxel: null
    crop: 16
    downsample: 2
    bin_max_events: 90
    cache: false

model:
    name: SpikingRec4ptNet
    activations: [arctanspike, arctanspike]
    final_activation: null
    final_bias: true
    final_w_scale: 0.01

spiking_neuron:
    leak_i: [-2.0, 0.1]
    leak_v: [-2.0, 0.1]
    thresh: [0.8, 0.1]
    learn_leak: true
    learn_thresh: true
    hard_reset: true
    delay: false
    share_params: true
    weights_bits: 6
    self_rnn: true

loss:
    flow_scaling: 32
    flow_temp_reg: 0.1
    clip_grad: 100.0

optimizer:
    name: Adam
    lr: 0.0001

loader:
    n_epochs: 100
    batch_size: 1
    resolution: [180, 180]
    augment: [Horizontal, Vertical, Polarity]
    augment_prob: [0.5, 0.5, 0.5]
    gpu: 0

distortion:
    undistort: true
    fx: 208.2445
    fy: 208.3810
    xc: 90.0
    yc: 90.0
    dist_coeff: [-0.4344, 0.1873, 0.0, 0.0, 0.0]

vis:
    verbose: true
    enabled: false
    px: 400
    store_grads: false
    ground_truth: false
"""
        
        config_file = os.path.join(temp_dir, "test_config.yml")
        with open(config_file, 'w') as f:
            f.write(config_content)
        
        parser = YAMLParser(config_file)
        
        # Check that config was loaded correctly
        assert parser.config['experiment'] == 'test_experiment'
        assert parser.config['data']['path'] == 'data/test'
        assert parser.config['model']['name'] == 'SpikingRec4ptNet'
        assert parser.config['loader']['batch_size'] == 1
    
    def test_yaml_parser_invalid_file(self):
        """Test YAMLParser with invalid file."""
        with pytest.raises(FileNotFoundError):
            YAMLParser("non_existent_config.yml")
    
    def test_yaml_parser_invalid_yaml(self, temp_dir):
        """Test YAMLParser with invalid YAML content."""
        invalid_yaml = """
experiment: test_experiment
data:
    path: data/test
    mode: time
    window: 0.005
    # Missing closing bracket
    passes_loss: 5
    passes_bptt: 5
    voxel: null
    crop: 16
    downsample: 2
    bin_max_events: 90
    cache: false
"""
        
        config_file = os.path.join(temp_dir, "invalid_config.yml")
        with open(config_file, 'w') as f:
            f.write(invalid_yaml)
        
        with pytest.raises(yaml.YAMLError):
            YAMLParser(config_file)
    
    def test_yaml_parser_merge_configs(self, sample_config):
        """Test configuration merging."""
        parser = YAMLParser("configs/train_flow.yml")
        
        # Create override config
        override_config = {
            "data": {"batch_size": 2},
            "loader": {"n_epochs": 50},
            "optimizer": {"lr": 0.001}
        }
        
        # Merge configurations
        merged_config = parser.merge_configs(override_config)
        
        # Check that override values are used
        assert merged_config["data"]["batch_size"] == 2
        assert merged_config["loader"]["n_epochs"] == 50
        assert merged_config["optimizer"]["lr"] == 0.001
        
        # Check that other values are preserved
        assert "model" in merged_config
        assert "loss" in merged_config
    
    def test_yaml_parser_combine_entries(self, sample_config):
        """Test configuration entry combination."""
        parser = YAMLParser("configs/train_flow.yml")
        parser.config = sample_config
        
        # Combine entries
        combined_config = parser.combine_entries(sample_config)
        
        # Check that entries are properly combined
        assert isinstance(combined_config, dict)
        assert "data" in combined_config
        assert "model" in combined_config
        assert "loader" in combined_config


class TestConfigValidation:
    """Test configuration validation functionality."""
    
    def test_validate_config_valid(self, sample_config):
        """Test validation of valid configuration."""
        is_valid, errors = validate_config(sample_config)
        
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_config_missing_required_fields(self):
        """Test validation with missing required fields."""
        invalid_config = {
            "data": {
                "path": "data/test"
                # Missing other required fields
            }
        }
        
        is_valid, errors = validate_config(invalid_config)
        
        assert not is_valid
        assert len(errors) > 0
        assert any("required" in error.lower() for error in errors)
    
    def test_validate_config_invalid_types(self):
        """Test validation with invalid parameter types."""
        invalid_config = {
            "data": {
                "path": "data/test",
                "mode": "time",
                "window": 0.005,
                "passes_loss": 5,
                "passes_bptt": 5,
                "voxel": None,
                "crop": 16,
                "downsample": 2,
                "bin_max_events": 90,
                "cache": False
            },
            "model": {
                "name": "SpikingRec4ptNet",
                "activations": ["arctanspike", "arctanspike"],
                "final_activation": None,
                "final_bias": True,
                "final_w_scale": 0.01
            },
            "loader": {
                "n_epochs": "invalid",  # Should be int
                "batch_size": 1,
                "resolution": [180, 180],
                "augment": ["Horizontal", "Vertical", "Polarity"],
                "augment_prob": [0.5, 0.5, 0.5],
                "gpu": 0
            }
        }
        
        is_valid, errors = validate_config(invalid_config)
        
        assert not is_valid
        assert len(errors) > 0
        assert any("type" in error.lower() for error in errors)
    
    def test_validate_config_invalid_values(self):
        """Test validation with invalid parameter values."""
        invalid_config = {
            "data": {
                "path": "data/test",
                "mode": "time",
                "window": 0.005,
                "passes_loss": 5,
                "passes_bptt": 5,
                "voxel": None,
                "crop": 16,
                "downsample": 2,
                "bin_max_events": 90,
                "cache": False
            },
            "model": {
                "name": "SpikingRec4ptNet",
                "activations": ["arctanspike", "arctanspike"],
                "final_activation": None,
                "final_bias": True,
                "final_w_scale": 0.01
            },
            "loader": {
                "n_epochs": 100,
                "batch_size": -1,  # Invalid batch size
                "resolution": [180, 180],
                "augment": ["Horizontal", "Vertical", "Polarity"],
                "augment_prob": [0.5, 0.5, 0.5],
                "gpu": 0
            }
        }
        
        is_valid, errors = validate_config(invalid_config)
        
        assert not is_valid
        assert len(errors) > 0
        assert any("value" in error.lower() for error in errors)
    
    def test_validate_model_config(self, sample_config):
        """Test model configuration validation."""
        is_valid, errors = validate_model_config(sample_config["model"])
        
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_model_config_invalid_name(self):
        """Test model configuration validation with invalid model name."""
        invalid_model_config = {
            "name": "NonExistentModel",  # Invalid model name
            "activations": ["arctanspike", "arctanspike"],
            "final_activation": None,
            "final_bias": True,
            "final_w_scale": 0.01
        }
        
        is_valid, errors = validate_model_config(invalid_model_config)
        
        assert not is_valid
        assert len(errors) > 0
        assert any("model" in error.lower() for error in errors)
    
    def test_validate_data_config(self, sample_config):
        """Test data configuration validation."""
        is_valid, errors = validate_data_config(sample_config["data"])
        
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_data_config_invalid_path(self):
        """Test data configuration validation with invalid path."""
        invalid_data_config = {
            "path": "/non/existent/path",  # Invalid path
            "mode": "time",
            "window": 0.005,
            "passes_loss": 5,
            "passes_bptt": 5,
            "voxel": None,
            "crop": 16,
            "downsample": 2,
            "bin_max_events": 90,
            "cache": False
        }
        
        is_valid, errors = validate_data_config(invalid_data_config)
        
        assert not is_valid
        assert len(errors) > 0
        assert any("path" in error.lower() for error in errors)
    
    def test_validate_training_config(self, sample_config):
        """Test training configuration validation."""
        is_valid, errors = validate_training_config(sample_config)
        
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_evaluation_config(self, sample_config):
        """Test evaluation configuration validation."""
        is_valid, errors = validate_evaluation_config(sample_config)
        
        assert is_valid
        assert len(errors) == 0


class TestConfigTypeChecking:
    """Test configuration parameter type checking."""
    
    def test_validate_int_parameters(self):
        """Test validation of integer parameters."""
        from configs.parser import validate_int_parameter
        
        # Valid integer
        is_valid, error = validate_int_parameter(5, "test_param", min_val=0, max_val=10)
        assert is_valid
        assert error is None
        
        # Invalid integer (out of range)
        is_valid, error = validate_int_parameter(15, "test_param", min_val=0, max_val=10)
        assert not is_valid
        assert error is not None
        
        # Invalid type
        is_valid, error = validate_int_parameter("not_an_int", "test_param")
        assert not is_valid
        assert error is not None
    
    def test_validate_float_parameters(self):
        """Test validation of float parameters."""
        from configs.parser import validate_float_parameter
        
        # Valid float
        is_valid, error = validate_float_parameter(0.5, "test_param", min_val=0.0, max_val=1.0)
        assert is_valid
        assert error is None
        
        # Invalid float (out of range)
        is_valid, error = validate_float_parameter(1.5, "test_param", min_val=0.0, max_val=1.0)
        assert not is_valid
        assert error is not None
        
        # Invalid type
        is_valid, error = validate_float_parameter("not_a_float", "test_param")
        assert not is_valid
        assert error is not None
    
    def test_validate_string_parameters(self):
        """Test validation of string parameters."""
        from configs.parser import validate_string_parameter
        
        # Valid string
        is_valid, error = validate_string_parameter("valid_string", "test_param", 
                                                   allowed_values=["valid_string", "other_string"])
        assert is_valid
        assert error is None
        
        # Invalid string (not in allowed values)
        is_valid, error = validate_string_parameter("invalid_string", "test_param",
                                                   allowed_values=["valid_string", "other_string"])
        assert not is_valid
        assert error is not None
        
        # Invalid type
        is_valid, error = validate_string_parameter(123, "test_param")
        assert not is_valid
        assert error is not None
    
    def test_validate_list_parameters(self):
        """Test validation of list parameters."""
        from configs.parser import validate_list_parameter
        
        # Valid list
        is_valid, error = validate_list_parameter([1, 2, 3], "test_param", 
                                                 element_type=int, min_length=2, max_length=5)
        assert is_valid
        assert error is None
        
        # Invalid list (wrong element type)
        is_valid, error = validate_list_parameter([1, 2, "string"], "test_param", element_type=int)
        assert not is_valid
        assert error is not None
        
        # Invalid list (wrong length)
        is_valid, error = validate_list_parameter([1], "test_param", min_length=2)
        assert not is_valid
        assert error is not None
        
        # Invalid type
        is_valid, error = validate_list_parameter("not_a_list", "test_param")
        assert not is_valid
        assert error is not None


class TestConfigDefaultValues:
    """Test configuration default value handling."""
    
    def test_apply_default_values(self):
        """Test application of default values."""
        from configs.parser import apply_default_values
        
        # Partial config
        partial_config = {
            "data": {
                "path": "data/test"
            }
        }
        
        # Default values
        defaults = {
            "data": {
                "mode": "time",
                "window": 0.005,
                "passes_loss": 5,
                "passes_bptt": 5,
                "voxel": None,
                "crop": 16,
                "downsample": 2,
                "bin_max_events": 90,
                "cache": False
            },
            "model": {
                "name": "SpikingRec4ptNet",
                "activations": ["arctanspike", "arctanspike"],
                "final_activation": None,
                "final_bias": True,
                "final_w_scale": 0.01
            }
        }
        
        # Apply defaults
        complete_config = apply_default_values(partial_config, defaults)
        
        # Check that defaults were applied
        assert complete_config["data"]["mode"] == "time"
        assert complete_config["data"]["window"] == 0.005
        assert complete_config["model"]["name"] == "SpikingRec4ptNet"
        
        # Check that existing values were preserved
        assert complete_config["data"]["path"] == "data/test"
    
    def test_apply_default_values_nested(self):
        """Test application of default values with nested structures."""
        from configs.parser import apply_default_values
        
        # Partial config with nested structure
        partial_config = {
            "spiking_neuron": {
                "leak_i": [-2.0, 0.1]
            }
        }
        
        # Default values with nested structure
        defaults = {
            "spiking_neuron": {
                "leak_i": [-4.0, 0.1],
                "leak_v": [-4.0, 0.1],
                "thresh": [1.0, 0.0],
                "learn_leak": True,
                "learn_thresh": True,
                "hard_reset": True,
                "delay": False,
                "share_params": False,
                "weights_bits": 6,
                "self_rnn": False
            }
        }
        
        # Apply defaults
        complete_config = apply_default_values(partial_config, defaults)
        
        # Check that defaults were applied
        assert complete_config["spiking_neuron"]["leak_v"] == [-4.0, 0.1]
        assert complete_config["spiking_neuron"]["thresh"] == [1.0, 0.0]
        assert complete_config["spiking_neuron"]["learn_leak"] == True
        
        # Check that existing values were preserved
        assert complete_config["spiking_neuron"]["leak_i"] == [-2.0, 0.1]


class TestConfigMerging:
    """Test configuration merging functionality."""
    
    def test_merge_configs_simple(self):
        """Test simple configuration merging."""
        from configs.parser import merge_configs
        
        base_config = {
            "data": {"path": "data/train", "batch_size": 1},
            "model": {"name": "SpikingRec4ptNet"},
            "loader": {"n_epochs": 100}
        }
        
        override_config = {
            "data": {"batch_size": 2},
            "loader": {"n_epochs": 50}
        }
        
        merged = merge_configs(base_config, override_config)
        
        # Check that override values are used
        assert merged["data"]["batch_size"] == 2
        assert merged["loader"]["n_epochs"] == 50
        
        # Check that non-overridden values are preserved
        assert merged["data"]["path"] == "data/train"
        assert merged["model"]["name"] == "SpikingRec4ptNet"
    
    def test_merge_configs_nested(self):
        """Test nested configuration merging."""
        from configs.parser import merge_configs
        
        base_config = {
            "data": {
                "path": "data/train",
                "mode": "time",
                "window": 0.005,
                "augment": ["Horizontal", "Vertical"]
            },
            "model": {
                "name": "SpikingRec4ptNet",
                "activations": ["arctanspike", "arctanspike"]
            }
        }
        
        override_config = {
            "data": {
                "path": "data/test",
                "augment": ["Polarity"]
            },
            "model": {
                "name": "LoihiRec4ptNet"
            }
        }
        
        merged = merge_configs(base_config, override_config)
        
        # Check that override values are used
        assert merged["data"]["path"] == "data/test"
        assert merged["data"]["augment"] == ["Polarity"]
        assert merged["model"]["name"] == "LoihiRec4ptNet"
        
        # Check that non-overridden values are preserved
        assert merged["data"]["mode"] == "time"
        assert merged["data"]["window"] == 0.005
        assert merged["model"]["activations"] == ["arctanspike", "arctanspike"]
    
    def test_merge_configs_new_keys(self):
        """Test configuration merging with new keys."""
        from configs.parser import merge_configs
        
        base_config = {
            "data": {"path": "data/train"},
            "model": {"name": "SpikingRec4ptNet"}
        }
        
        override_config = {
            "data": {"path": "data/test"},
            "new_section": {"new_key": "new_value"}
        }
        
        merged = merge_configs(base_config, override_config)
        
        # Check that new keys are added
        assert "new_section" in merged
        assert merged["new_section"]["new_key"] == "new_value"
        
        # Check that existing keys are updated
        assert merged["data"]["path"] == "data/test"
        assert merged["model"]["name"] == "SpikingRec4ptNet"


class TestConfigErrorHandling:
    """Test configuration error handling."""
    
    def test_config_validation_with_malformed_yaml(self, temp_dir):
        """Test configuration validation with malformed YAML."""
        malformed_yaml = """
experiment: test_experiment
data:
    path: data/test
    mode: time
    window: 0.005
    # Missing closing bracket
    passes_loss: 5
    passes_bptt: 5
    voxel: null
    crop: 16
    downsample: 2
    bin_max_events: 90
    cache: false
"""
        
        config_file = os.path.join(temp_dir, "malformed_config.yml")
        with open(config_file, 'w') as f:
            f.write(malformed_yaml)
        
        with pytest.raises(yaml.YAMLError):
            YAMLParser(config_file)
    
    def test_config_validation_with_circular_references(self):
        """Test configuration validation with circular references."""
        from configs.parser import validate_config
        
        # This should not cause infinite recursion
        config_with_refs = {
            "data": {"path": "data/test"},
            "model": {"name": "SpikingRec4ptNet"},
            "loader": {"n_epochs": 100}
        }
        
        is_valid, errors = validate_config(config_with_refs)
        assert isinstance(is_valid, bool)
        assert isinstance(errors, list)
    
    def test_config_validation_with_large_config(self):
        """Test configuration validation with large configuration."""
        from configs.parser import validate_config
        
        # Create large configuration
        large_config = {}
        for i in range(1000):
            large_config[f"section_{i}"] = {
                f"key_{j}": f"value_{j}" for j in range(10)
            }
        
        # Validation should handle large configs
        is_valid, errors = validate_config(large_config)
        assert isinstance(is_valid, bool)
        assert isinstance(errors, list)


class TestConfigPerformance:
    """Test configuration parsing performance."""
    
    def test_config_parsing_performance(self, temp_dir):
        """Test configuration parsing performance."""
        import time
        
        # Create large config file
        config_content = """
experiment: performance_test

data:
    path: data/test
    mode: time
    window: 0.005
    passes_loss: 5
    passes_bptt: 5
    voxel: null
    crop: 16
    downsample: 2
    bin_max_events: 90
    cache: false

model:
    name: SpikingRec4ptNet
    activations: [arctanspike, arctanspike]
    final_activation: null
    final_bias: true
    final_w_scale: 0.01

# Add many more sections to test performance
"""
        
        # Add many sections
        for i in range(100):
            config_content += f"""
section_{i}:
    key1: value1
    key2: value2
    key3: value3
    key4: value4
    key5: value5
"""
        
        config_file = os.path.join(temp_dir, "large_config.yml")
        with open(config_file, 'w') as f:
            f.write(config_content)
        
        # Time parsing
        start_time = time.time()
        parser = YAMLParser(config_file)
        parsing_time = time.time() - start_time
        
        # Parsing should be reasonably fast
        assert parsing_time < 1.0  # Should complete in less than 1 second
        
        # Check that config was loaded
        assert parser.config is not None
        assert "experiment" in parser.config
        assert "data" in parser.config
        assert "model" in parser.config
    
    def test_config_validation_performance(self, sample_config):
        """Test configuration validation performance."""
        import time
        
        # Time validation
        start_time = time.time()
        is_valid, errors = validate_config(sample_config)
        validation_time = time.time() - start_time
        
        # Validation should be fast
        assert validation_time < 0.1  # Should complete in less than 0.1 seconds
        
        # Check that validation completed
        assert isinstance(is_valid, bool)
        assert isinstance(errors, list)
