"""
Unit tests for SNN models and submodules.

Tests cover:
- Spiking neural network components (ConvLIF, ConvLoihiLIF, etc.)
- Model architectures (SpikingRec4ptNet, LoihiRec4ptNet, etc.)
- Forward pass functionality
- State management
- Quantization
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

from models.spiking_submodules import (
    ConvLIF, ConvLoihiLIF, ConvLIFRecurrent, ConvLoihiLIFRecurrent,
    SpikingRecurrentConvLayer
)
from models.model import (
    SpikingRec4ptNet, LoihiRec4ptNet, SplitSpikingRec4ptNet,
    SplitLoihiRec4ptNet, SpikingEV4ptNet, LoihiEV4ptNet
)


class TestConvLIF:
    """Test ConvLIF spiking neuron implementation."""
    
    def test_conv_lif_initialization(self, device):
        """Test ConvLIF initialization with different parameters."""
        # Test basic initialization
        layer = ConvLIF(
            input_size=32,
            hidden_size=64,
            kernel_size=3,
            device=device
        )
        
        assert layer.input_size == 32
        assert layer.hidden_size == 64
        assert layer.ff.in_channels == 32
        assert layer.ff.out_channels == 64
        assert layer.ff.kernel_size == (3, 3)
    
    def test_conv_lif_forward_pass(self, device):
        """Test ConvLIF forward pass with different input shapes."""
        layer = ConvLIF(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            device=device
        )
        
        # Test with different input shapes
        input_shapes = [
            (1, 2, 64, 64),  # Single batch
            (4, 2, 64, 64),  # Multiple batches
            (1, 2, 32, 32),  # Different spatial size
        ]
        
        for shape in input_shapes:
            input_tensor = torch.randn(shape, device=device)
            output, state = layer(input_tensor, None)
            
            # Check output shape
            expected_shape = (shape[0], 32, shape[2], shape[3])
            assert output.shape == expected_shape
            assert output.dtype == input_tensor.dtype
            assert output.device == input_tensor.device
            
            # Check state structure
            assert len(state) == 4  # i, v, z, ff
            assert state[0].shape == expected_shape  # current
            assert state[1].shape == expected_shape  # voltage
            assert state[2].shape == expected_shape  # spikes
            assert state[3].shape == expected_shape  # feedforward
    
    def test_conv_lif_state_management(self, device):
        """Test ConvLIF state management and persistence."""
        layer = ConvLIF(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            device=device
        )
        
        input_tensor = torch.randn(1, 2, 32, 32, device=device)
        
        # First forward pass with no previous state
        output1, state1 = layer(input_tensor, None)
        
        # Second forward pass with previous state
        output2, state2 = layer(input_tensor, state1)
        
        # States should be different (due to temporal dynamics)
        assert not torch.equal(state1[0], state2[0])  # Current should differ
        assert not torch.equal(state1[1], state2[1])  # Voltage should differ
    
    def test_conv_lif_parameter_learning(self, device):
        """Test that ConvLIF parameters can be learned."""
        layer = ConvLIF(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            learn_leak=True,
            learn_thresh=True,
            device=device
        )
        
        # Check that parameters are learnable
        assert layer.leak_i.requires_grad
        assert layer.leak_v.requires_grad
        assert layer.thresh.requires_grad
        assert layer.ff.weight.requires_grad
    
    def test_conv_lif_activation_functions(self, device):
        """Test ConvLIF with different activation functions."""
        activations = ["arctanspike", "sigmoid", "relu"]
        
        for activation in activations:
            layer = ConvLIF(
                input_size=2,
                hidden_size=32,
                kernel_size=3,
                activation=activation,
                device=device
            )
            
            input_tensor = torch.randn(1, 2, 32, 32, device=device)
            output, state = layer(input_tensor, None)
            
            # Output should be binary for spiking activations
            if activation == "arctanspike":
                assert torch.all((output == 0) | (output == 1))


class TestConvLoihiLIF:
    """Test ConvLoihiLIF Loihi-compatible implementation."""
    
    def test_conv_loihi_lif_initialization(self, device):
        """Test ConvLoihiLIF initialization with Loihi-specific parameters."""
        layer = ConvLoihiLIF(
            input_size=32,
            hidden_size=64,
            kernel_size=3,
            weights_bits=6,
            device=device
        )
        
        assert layer.input_size == 32
        assert layer.hidden_size == 64
        assert layer.delay == False  # Default delay setting
        assert layer.hard_reset == True  # Loihi requires hard reset
        assert layer.detach == False  # Loihi doesn't support detach
    
    def test_conv_loihi_lif_quantization(self, device):
        """Test ConvLoihiLIF quantization parameters."""
        layer = ConvLoihiLIF(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            weights_bits=6,
            device=device
        )
        
        # Check that parameters are quantized
        # Weights should be in range [-1, 1-2/256]
        weight_range = layer.ff.weight.data
        assert torch.all(weight_range >= -1.0)
        assert torch.all(weight_range <= 1.0 - 2/256)
        
        # Thresholds should be in range [0, 2]
        thresh_range = layer.thresh.data
        assert torch.all(thresh_range >= 0.0)
        assert torch.all(thresh_range <= 2.0)
        
        # Leaks should be in range [0, 1]
        leak_i_range = layer.leak_i.data
        leak_v_range = layer.leak_v.data
        assert torch.all(leak_i_range >= 0.0)
        assert torch.all(leak_i_range <= 1.0)
        assert torch.all(leak_v_range >= 0.0)
        assert torch.all(leak_v_range <= 1.0)
    
    def test_conv_loihi_lif_forward_pass(self, device):
        """Test ConvLoihiLIF forward pass with quantized operations."""
        layer = ConvLoihiLIF(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            weights_bits=6,
            device=device
        )
        
        input_tensor = torch.randn(1, 2, 32, 32, device=device)
        output, state = layer(input_tensor, None)
        
        # Check output properties
        assert output.shape == (1, 32, 32, 32)
        assert output.dtype == input_tensor.dtype
        assert torch.all((output == 0) | (output == 1))  # Binary spikes
    
    def test_conv_loihi_lif_delay(self, device):
        """Test ConvLoihiLIF with axonal delays."""
        layer = ConvLoihiLIF(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            delay=True,
            device=device
        )
        
        assert layer.delay == True
        
        input_tensor = torch.randn(1, 2, 32, 32, device=device)
        output, state = layer(input_tensor, None)
        
        # With delay, the output should be different
        assert output.shape == (1, 32, 32, 32)


class TestConvLIFRecurrent:
    """Test ConvLIFRecurrent recurrent spiking implementation."""
    
    def test_conv_lif_recurrent_initialization(self, device):
        """Test ConvLIFRecurrent initialization."""
        layer = ConvLIFRecurrent(
            input_size=32,
            hidden_size=64,
            kernel_size=3,
            device=device
        )
        
        assert layer.input_size == 32
        assert layer.hidden_size == 64
        assert hasattr(layer, 'ff')  # Feedforward connection
        assert hasattr(layer, 'rec')  # Recurrent connection
    
    def test_conv_lif_recurrent_forward_pass(self, device):
        """Test ConvLIFRecurrent forward pass with recurrence."""
        layer = ConvLIFRecurrent(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            device=device
        )
        
        input_tensor = torch.randn(1, 2, 32, 32, device=device)
        
        # First forward pass
        output1, state1 = layer(input_tensor, None)
        
        # Second forward pass with recurrence
        output2, state2 = layer(input_tensor, state1)
        
        # Outputs should be different due to recurrence
        assert not torch.equal(output1, output2)
    
    def test_conv_lif_recurrent_self_rnn(self, device):
        """Test ConvLIFRecurrent with self-recurrent connections."""
        layer = ConvLIFRecurrent(
            input_size=2,
            hidden_size=32,
            kernel_size=3,
            self_rnn=True,
            device=device
        )
        
        # With self_rnn=True, recurrent connection should be 1x1
        assert layer.rec.kernel_size == (1, 1)
        assert layer.rec.groups == 32  # Grouped convolution


class TestSpikingRecurrentConvLayer:
    """Test SpikingRecurrentConvLayer wrapper."""
    
    def test_spiking_recurrent_conv_layer_lif(self, device):
        """Test SpikingRecurrentConvLayer with LIF neurons."""
        layer = SpikingRecurrentConvLayer(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            recurrent_block_type="lif",
            device=device
        )
        
        assert isinstance(layer.recurrent_block, ConvLIFRecurrent)
        assert layer.recurrent_block.input_size == 32
        assert layer.recurrent_block.hidden_size == 64
    
    def test_spiking_recurrent_conv_layer_loihi(self, device):
        """Test SpikingRecurrentConvLayer with Loihi neurons."""
        layer = SpikingRecurrentConvLayer(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            recurrent_block_type="loihi",
            device=device
        )
        
        assert isinstance(layer.recurrent_block, ConvLoihiLIFRecurrent)
        assert layer.recurrent_block.input_size == 32
        assert layer.recurrent_block.hidden_size == 64


class TestSpikingRec4ptNet:
    """Test SpikingRec4ptNet model architecture."""
    
    def test_spiking_rec4pt_net_initialization(self, sample_model_config, device):
        """Test SpikingRec4ptNet initialization."""
        model = SpikingRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        )
        
        assert hasattr(model, 'encoder_unet')
        assert hasattr(model, 'crop')
        assert model.crop == 16
    
    def test_spiking_rec4pt_net_forward_pass(self, sample_model_config, device):
        """Test SpikingRec4ptNet forward pass."""
        model = SpikingRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        with torch.no_grad():
            output = model(input_tensor)
        
        # Check output structure
        assert 'flow_vectors' in output
        assert 'spikes' in output
        assert 'activity' in output
        
        # Check flow vectors shape (8 for 4-point flow)
        assert output['flow_vectors'].shape == (1, 8, 1, 1)
        
        # Check spikes shape
        assert len(output['spikes']) > 0
        
        # Check activity structure
        assert isinstance(output['activity'], dict)
    
    def test_spiking_rec4pt_net_state_management(self, sample_model_config, device):
        """Test SpikingRec4ptNet state management."""
        model = SpikingRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        # Test state reset
        model.reset_states()
        assert model.encoder_unet.states == [None] * model.encoder_unet.num_states
        
        # Test state detaching
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        with torch.no_grad():
            model(input_tensor)
        
        model.detach_states()
        # States should be detached (no gradients)
        for state in model.encoder_unet.states:
            if state is not None:
                if isinstance(state, tuple):
                    for s in state:
                        assert not s.requires_grad
                else:
                    assert not state.requires_grad
    
    def test_spiking_rec4pt_net_activity_storage(self, sample_model_config, device):
        """Test SpikingRec4ptNet activity storage."""
        model = SpikingRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        # Enable activity storage
        model.store_activity()
        assert model.encoder_unet._store_activity == True
        
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        
        with torch.no_grad():
            output = model(input_tensor)
        
        # Activity should be stored
        assert 'activity' in output
        assert isinstance(output['activity'], dict)


class TestLoihiRec4ptNet:
    """Test LoihiRec4ptNet Loihi-compatible model."""
    
    def test_loihi_rec4pt_net_initialization(self, sample_model_config, device):
        """Test LoihiRec4ptNet initialization."""
        model = LoihiRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        assert hasattr(model, 'encoder_unet')
        assert model.encoder_unet.recurrent_block_type == "loihi"
    
    def test_loihi_rec4pt_net_quantization(self, sample_model_config, device):
        """Test LoihiRec4ptNet quantization properties."""
        model = LoihiRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        # Check that all parameters are quantized for Loihi
        for name, param in model.named_parameters():
            if 'weight' in name:
                # Weights should be quantized
                assert torch.all(param.data >= -1.0)
                assert torch.all(param.data <= 1.0 - 2/256)
            elif 'thresh' in name:
                # Thresholds should be quantized
                assert torch.all(param.data >= 0.0)
                assert torch.all(param.data <= 2.0)
            elif 'leak' in name:
                # Leaks should be quantized
                assert torch.all(param.data >= 0.0)
                assert torch.all(param.data <= 1.0)


class TestModelVariants:
    """Test different model variants."""
    
    def test_split_models(self, sample_model_config, device):
        """Test split model variants."""
        # Test SplitSpikingRec4ptNet
        split_model = SplitSpikingRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        assert split_model.num_output_channels == 2  # Split models have 2 outputs
        
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        with torch.no_grad():
            output = split_model(input_tensor)
        
        # Split models should output 2 channels
        assert output['flow_vectors'].shape == (1, 2, 1, 1)
    
    def test_loihi_models(self, sample_model_config, device):
        """Test Loihi-compatible models."""
        loihi_model = LoihiRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        # Loihi models should have delay enabled
        assert loihi_model.encoder_unet.recurrent_block_type == "loihi"
        
        input_tensor = torch.randn(1, 2, 180, 180, device=device)
        with torch.no_grad():
            output = loihi_model(input_tensor)
        
        # Should produce valid output
        assert 'flow_vectors' in output
        assert output['flow_vectors'].shape == (1, 8, 1, 1)


class TestModelEdgeCases:
    """Test model edge cases and error handling."""
    
    def test_model_with_different_crop_sizes(self, sample_model_config, device):
        """Test models with different crop sizes."""
        crop_sizes = [None, 8, 16, 32]
        
        for crop_size in crop_sizes:
            model = SpikingRec4ptNet(
                kwargs=sample_model_config,
                crop=crop_size,
                num_bins=2
            ).to(device)
            
            input_tensor = torch.randn(1, 2, 180, 180, device=device)
            
            with torch.no_grad():
                output = model(input_tensor)
            
            # Should produce valid output regardless of crop size
            assert 'flow_vectors' in output
            assert output['flow_vectors'].shape[0] == 1  # Batch size
    
    def test_model_with_different_num_bins(self, sample_model_config, device):
        """Test models with different number of bins."""
        num_bins_list = [2, 4, 8, 16]
        
        for num_bins in num_bins_list:
            model = SpikingRec4ptNet(
                kwargs=sample_model_config,
                crop=16,
                num_bins=num_bins
            ).to(device)
            
            input_tensor = torch.randn(1, num_bins, 180, 180, device=device)
            
            with torch.no_grad():
                output = model(input_tensor)
            
            # Should produce valid output
            assert 'flow_vectors' in output
    
    def test_model_gradient_flow(self, sample_model_config, device):
        """Test that gradients flow properly through the model."""
        model = SpikingRec4ptNet(
            kwargs=sample_model_config,
            crop=16,
            num_bins=2
        ).to(device)
        
        model.train()
        input_tensor = torch.randn(1, 2, 180, 180, device=device, requires_grad=True)
        
        output = model(input_tensor)
        loss = output['flow_vectors'].sum()
        loss.backward()
        
        # Check that gradients are computed
        assert input_tensor.grad is not None
        assert not torch.all(input_tensor.grad == 0)
        
        # Check that model parameters have gradients
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None


@pytest.mark.parametrize("model_class", [
    SpikingRec4ptNet,
    LoihiRec4ptNet,
    SplitSpikingRec4ptNet,
    SplitLoihiRec4ptNet
])
def test_model_consistency(model_class, sample_model_config, device):
    """Test that all model variants produce consistent outputs."""
    model = model_class(
        kwargs=sample_model_config,
        crop=16,
        num_bins=2
    ).to(device)
    
    model.eval()
    input_tensor = torch.randn(1, 2, 180, 180, device=device)
    
    with torch.no_grad():
        output1 = model(input_tensor)
        output2 = model(input_tensor)
    
    # Outputs should be identical for same input in eval mode
    assert torch.allclose(output1['flow_vectors'], output2['flow_vectors'])
