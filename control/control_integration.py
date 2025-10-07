"""
Control Integration Module for Neuromorphic Vision-to-Control Pipeline

This module integrates the neuromorphic vision system with the flight controller
to generate real-time control signals for autonomous quadrotor flight.
"""

import torch
import numpy as np
import time
import threading
from typing import Dict, Optional, Callable, Any, List
from dataclasses import dataclass
from queue import Queue
import logging

from control.flight_controller import (
    FlightController, ControlCommand, QuadrotorState, ControlMode
)
from models.model import SpikingRec4ptNet, LoihiRec4ptNet, SplitLoihiRec4ptNet
from utils.utils import load_model
from utils.homography import HomographyWarping


@dataclass
class ControlConfig:
    """Configuration for control integration."""
    # Model configuration
    model_path: str
    model_type: str = "SpikingRec4ptNet"  # or "LoihiRec4ptNet" or "SplitLoihiRec4ptNet"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Control parameters
    control_frequency: float = 30.0  # Hz
    vision_frequency: float = 30.0   # Hz
    
    # Sensor parameters
    sensor_size: tuple = (180, 240)
    focal_length: float = 208.0
    
    # Control limits
    max_velocity: float = 2.0
    max_angular_velocity: float = 1.0
    max_thrust: float = 1.0
    min_thrust: float = 0.1
    
    # Safety parameters
    emergency_landing_threshold: float = 0.1
    max_altitude: float = 5.0
    min_altitude: float = 0.1


class ControlIntegration:
    """Main control integration class."""
    
    def __init__(self, config: ControlConfig):
        """
        Initialize control integration.
        
        Args:
            config: Control configuration
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self._init_model()
        self._init_flight_controller()
        self._init_homography()
        
        # Control state
        self.is_running = False
        self.emergency_stop = False
        self.current_command = None
        self.last_flow_time = 0.0
        
        # Threading
        self.control_thread = None
        self.vision_thread = None
        self.control_queue = Queue(maxsize=10)
        self.vision_queue = Queue(maxsize=10)
        
        # Callbacks
        self.control_callback: Optional[Callable[[ControlCommand], None]] = None
        self.state_callback: Optional[Callable[[QuadrotorState], None]] = None
        self.error_callback: Optional[Callable[[str], None]] = None
        
        # Performance monitoring
        self.performance_stats = {
            "control_frequency": 0.0,
            "vision_frequency": 0.0,
            "control_latency": 0.0,
            "vision_latency": 0.0,
            "total_commands": 0,
            "total_flow_updates": 0
        }
        
        # Safety monitoring
        self.safety_monitor = SafetyMonitor(config)
        
    def _init_model(self):
        """Initialize the neuromorphic vision model."""
        try:
            # Load model based on type
            if self.config.model_type == "SpikingRec4ptNet":
                self.model = SpikingRec4ptNet(
                    kwargs={
                        "name": "SpikingRec4ptNet",
                        "activations": ["arctanspike", "arctanspike"],
                        "final_activation": None,
                        "final_bias": True,
                        "final_w_scale": 0.01
                    },
                    crop=16,
                    num_bins=2
                ).to(self.config.device)
            elif self.config.model_type == "LoihiRec4ptNet":
                self.model = LoihiRec4ptNet(
                    kwargs={
                        "name": "LoihiRec4ptNet",
                        "activations": ["arctanspike", "arctanspike"],
                        "final_activation": None,
                        "final_bias": True,
                        "final_w_scale": 0.01
                    },
                    crop=16,
                    num_bins=2
                ).to(self.config.device)
            elif self.config.model_type == "SplitLoihiRec4ptNet":
                self.model = SplitLoihiRec4ptNet(
                    kwargs={
                        "name": "SplitLoihiRec4ptNet",
                        "activations": ["arctanspike", "arctanspike"],
                        "final_activation": None,
                        "final_bias": True,
                        "crop": 16,
                        "spiking_neuron": {
                            "leak_i": [-2.0, 0.1],
                            "leak_v": [-2.0, 0.1],
                            "thresh": [0.8, 0.1],
                            "learn_leak": True,
                            "learn_thresh": True,
                            "hard_reset": True,
                            "delay": False,
                            "share_params": True,
                            "weights_bits": 6
                        }
                    },
                    crop=16,
                    num_bins=2
                ).to(self.config.device)
            else:
                raise ValueError(f"Unknown model type: {self.config.model_type}")
            
            # Load trained weights
            if self.config.model_path:
                self.model = load_model(self.config.model_path, self.model, self.config.device)
            
            self.model.eval()
            self.logger.info(f"Model {self.config.model_type} loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize model: {e}")
            raise
    
    def _init_flight_controller(self):
        """Initialize the flight controller."""
        from control.flight_controller import ControlLimits
        
        control_limits = ControlLimits(
            max_velocity=self.config.max_velocity,
            max_angular_velocity=self.config.max_angular_velocity,
            max_thrust=self.config.max_thrust,
            min_thrust=self.config.min_thrust
        )
        
        self.flight_controller = FlightController(
            sensor_size=self.config.sensor_size,
            focal_length=self.config.focal_length,
            control_limits=control_limits
        )
        
        self.logger.info("Flight controller initialized successfully")
    
    def _init_homography(self):
        """Initialize homography warping."""
        # Create mock config for homography
        mock_config = {
            "loss": {"flow_scaling": 32},
            "loader": {
                "batch_size": 1, 
                "device": self.config.device,
                "resolution": [180, 180]
            }
        }
        
        self.homography = HomographyWarping(
            mock_config,
            flow_scaling=32
        )
        
        self.logger.info("Homography warping initialized successfully")
    
    def set_control_callback(self, callback: Callable[[ControlCommand], None]):
        """Set control command callback."""
        self.control_callback = callback
    
    def set_state_callback(self, callback: Callable[[QuadrotorState], None]):
        """Set quadrotor state callback."""
        self.state_callback = callback
    
    def set_error_callback(self, callback: Callable[[str], None]):
        """Set error callback."""
        self.error_callback = callback
    
    def start(self):
        """Start the control integration."""
        if self.is_running:
            self.logger.warning("Control integration is already running")
            return
        
        self.is_running = True
        self.emergency_stop = False
        
        # Start control thread
        self.control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self.control_thread.start()
        
        # Start vision thread
        self.vision_thread = threading.Thread(target=self._vision_loop, daemon=True)
        self.vision_thread.start()
        
        self.logger.info("Control integration started")
    
    def stop(self):
        """Stop the control integration."""
        self.is_running = False
        self.emergency_stop = True
        
        # Wait for threads to finish
        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=1.0)
        
        if self.vision_thread and self.vision_thread.is_alive():
            self.vision_thread.join(timeout=1.0)
        
        self.logger.info("Control integration stopped")
    
    def emergency_stop_control(self):
        """Emergency stop the control system."""
        self.emergency_stop = True
        self.flight_controller.emergency_land()
        self.logger.warning("Emergency stop activated")
    
    def update_quadrotor_state(self, state: QuadrotorState):
        """Update quadrotor state."""
        self.flight_controller.update_state(state)
        
        # Check safety
        if not self.safety_monitor.check_state(state):
            self.emergency_stop_control()
            if self.error_callback:
                self.error_callback("Safety violation detected")
    
    def process_vision_data(self, event_data: Dict[str, torch.Tensor]):
        """
        Process vision data and generate control commands.
        
        Args:
            event_data: Event data from the vision system
        """
        if not self.is_running or self.emergency_stop:
            return
        
        try:
            # Put vision data in queue for processing
            self.vision_queue.put({
                "data": event_data,
                "timestamp": time.time()
            })
            
        except Exception as e:
            self.logger.error(f"Error processing vision data: {e}")
            if self.error_callback:
                self.error_callback(f"Vision processing error: {e}")
    
    def _vision_loop(self):
        """Vision processing loop."""
        last_time = time.time()
        
        while self.is_running and not self.emergency_stop:
            try:
                # Get vision data from queue
                if not self.vision_queue.empty():
                    vision_data = self.vision_queue.get(timeout=0.1)
                    
                    # Process vision data
                    self._process_vision_data(vision_data)
                    
                    # Update performance stats
                    current_time = time.time()
                    dt = current_time - last_time
                    if dt > 0:
                        self.performance_stats["vision_frequency"] = 1.0 / dt
                    last_time = current_time
                    
                    self.performance_stats["total_flow_updates"] += 1
                
                # Sleep to maintain frequency
                time.sleep(1.0 / self.config.vision_frequency)
                
            except Exception as e:
                self.logger.error(f"Error in vision loop: {e}")
                if self.error_callback:
                    self.error_callback(f"Vision loop error: {e}")
    
    def _process_vision_data(self, vision_data: Dict[str, Any]):
        """Process vision data and generate optical flow."""
        try:
            event_data = vision_data["data"]
            timestamp = vision_data["timestamp"]
            
            # Preprocess event data
            if "net_input" in event_data:
                input_tensor = event_data["net_input"]
            else:
                # Convert event data to input tensor
                input_tensor = self._convert_events_to_tensor(event_data)
            
            # Run inference
            with torch.no_grad():
                output = self.model(input_tensor)
            
            # Extract flow vectors
            if "flow_vectors" in output:
                flow_vectors = output["flow_vectors"]
                
                # Generate control command
                control_cmd = self.flight_controller.process_optical_flow(flow_vectors)
                
                # Put control command in queue
                self.control_queue.put({
                    "command": control_cmd,
                    "timestamp": timestamp
                })
                
                self.last_flow_time = timestamp
                
        except Exception as e:
            self.logger.error(f"Error processing vision data: {e}")
            if self.error_callback:
                self.error_callback(f"Vision processing error: {e}")
    
    def _convert_events_to_tensor(self, event_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Convert event data to input tensor."""
        # This is a simplified conversion - in practice, you'd use the full preprocessing pipeline
        if "net_input" in event_data:
            return event_data["net_input"]
        
        # Create dummy input tensor
        return torch.randn(1, 2, self.config.sensor_size[0], self.config.sensor_size[1], 
                          device=self.config.device)
    
    def _control_loop(self):
        """Control command generation loop."""
        last_time = time.time()
        
        while self.is_running and not self.emergency_stop:
            try:
                # Get control command from queue
                if not self.control_queue.empty():
                    control_data = self.control_queue.get(timeout=0.1)
                    
                    # Execute control command
                    self._execute_control_command(control_data)
                    
                    # Update performance stats
                    current_time = time.time()
                    dt = current_time - last_time
                    if dt > 0:
                        self.performance_stats["control_frequency"] = 1.0 / dt
                    last_time = current_time
                    
                    self.performance_stats["total_commands"] += 1
                
                # Sleep to maintain frequency
                time.sleep(1.0 / self.config.control_frequency)
                
            except Exception as e:
                self.logger.error(f"Error in control loop: {e}")
                if self.error_callback:
                    self.error_callback(f"Control loop error: {e}")
    
    def _execute_control_command(self, control_data: Dict[str, Any]):
        """Execute control command."""
        try:
            control_cmd = control_data["command"]
            timestamp = control_data["timestamp"]
            
            # Calculate control latency
            current_time = time.time()
            latency = current_time - timestamp
            self.performance_stats["control_latency"] = latency
            
            # Store current command
            self.current_command = control_cmd
            
            # Execute control command via callback
            if self.control_callback:
                self.control_callback(control_cmd)
            
        except Exception as e:
            self.logger.error(f"Error executing control command: {e}")
            if self.error_callback:
                self.error_callback(f"Control execution error: {e}")
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        return self.performance_stats.copy()
    
    def get_control_summary(self) -> Dict[str, Any]:
        """Get control system summary."""
        return {
            "is_running": self.is_running,
            "emergency_stop": self.emergency_stop,
            "current_command": self.current_command.__dict__ if self.current_command else None,
            "performance_stats": self.performance_stats,
            "safety_status": self.safety_monitor.get_status()
        }


class SafetyMonitor:
    """Safety monitoring for the control system."""
    
    def __init__(self, config: ControlConfig):
        """
        Initialize safety monitor.
        
        Args:
            config: Control configuration
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Safety thresholds
        self.max_altitude = config.max_altitude
        self.min_altitude = config.min_altitude
        self.emergency_landing_threshold = config.emergency_landing_threshold
        
        # Safety state
        self.safety_violations = []
        self.last_safety_check = 0.0
        
    def check_state(self, state: QuadrotorState) -> bool:
        """
        Check if quadrotor state is safe.
        
        Args:
            state: Current quadrotor state
            
        Returns:
            True if state is safe, False otherwise
        """
        current_time = time.time()
        self.last_safety_check = current_time
        
        # Check altitude limits
        if state.position[2] > self.max_altitude:
            self._record_violation("Altitude too high", state.position[2])
            return False
        
        if state.position[2] < self.min_altitude:
            self._record_violation("Altitude too low", state.position[2])
            return False
        
        # Check velocity limits
        velocity_magnitude = np.linalg.norm(state.velocity)
        if velocity_magnitude > self.config.max_velocity * 1.5:  # 50% safety margin
            self._record_violation("Velocity too high", velocity_magnitude)
            return False
        
        # Check angular velocity limits
        angular_velocity_magnitude = np.linalg.norm(state.angular_velocity)
        if angular_velocity_magnitude > self.config.max_angular_velocity * 1.5:
            self._record_violation("Angular velocity too high", angular_velocity_magnitude)
            return False
        
        return True
    
    def _record_violation(self, violation_type: str, value: float):
        """Record a safety violation."""
        violation = {
            "type": violation_type,
            "value": value,
            "timestamp": time.time()
        }
        self.safety_violations.append(violation)
        self.logger.warning(f"Safety violation: {violation_type} = {value}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get safety monitor status."""
        return {
            "last_check": self.last_safety_check,
            "violations": len(self.safety_violations),
            "recent_violations": self.safety_violations[-5:] if self.safety_violations else []
        }


class ControlSignalRecorder:
    """Records control signals for analysis and debugging."""
    
    def __init__(self, max_records: int = 1000):
        """
        Initialize control signal recorder.
        
        Args:
            max_records: Maximum number of records to keep
        """
        self.max_records = max_records
        self.records = []
        self.logger = logging.getLogger(__name__)
    
    def record_control_command(self, command: ControlCommand, state: QuadrotorState):
        """Record a control command and state."""
        record = {
            "timestamp": time.time(),
            "command": {
                "thrust": command.thrust,
                "roll_rate": command.roll_rate,
                "pitch_rate": command.pitch_rate,
                "yaw_rate": command.yaw_rate,
                "mode": command.mode.value
            },
            "state": {
                "position": state.position.tolist(),
                "velocity": state.velocity.tolist(),
                "attitude": state.attitude.tolist(),
                "angular_velocity": state.angular_velocity.tolist()
            }
        }
        
        self.records.append(record)
        
        # Keep only recent records
        if len(self.records) > self.max_records:
            self.records.pop(0)
    
    def get_records(self, last_n: Optional[int] = None) -> List[Dict]:
        """Get recorded control signals."""
        if last_n is None:
            return self.records.copy()
        else:
            return self.records[-last_n:].copy()
    
    def save_records(self, filename: str):
        """Save records to file."""
        import json
        
        try:
            with open(filename, 'w') as f:
                json.dump(self.records, f, indent=2)
            self.logger.info(f"Control records saved to {filename}")
        except Exception as e:
            self.logger.error(f"Failed to save control records: {e}")


# Example usage and testing
def create_test_control_integration() -> ControlIntegration:
    """Create a test control integration."""
    config = ControlConfig(
        model_path="models/trained_model.pth",
        model_type="SpikingRec4ptNet",
        device="cpu",
        control_frequency=30.0,
        vision_frequency=30.0
    )
    
    return ControlIntegration(config)


def test_control_integration():
    """Test control integration."""
    # Create control integration
    control_integration = create_test_control_integration()
    
    # Set up callbacks
    def control_callback(command: ControlCommand):
        print(f"Control command: {command.mode.value}")
        print(f"  Thrust: {command.thrust:.3f}")
        print(f"  Roll rate: {command.roll_rate:.3f}")
        print(f"  Pitch rate: {command.pitch_rate:.3f}")
        print(f"  Yaw rate: {command.yaw_rate:.3f}")
    
    def state_callback(state: QuadrotorState):
        print(f"State update: pos={state.position}, vel={state.velocity}")
    
    def error_callback(error: str):
        print(f"Error: {error}")
    
    control_integration.set_control_callback(control_callback)
    control_integration.set_state_callback(state_callback)
    control_integration.set_error_callback(error_callback)
    
    # Start control integration
    control_integration.start()
    
    # Simulate some vision data
    for i in range(10):
        event_data = {
            "net_input": torch.randn(1, 2, 180, 240)
        }
        control_integration.process_vision_data(event_data)
        time.sleep(0.1)
    
    # Stop control integration
    control_integration.stop()
    
    # Print performance stats
    stats = control_integration.get_performance_stats()
    print(f"Performance stats: {stats}")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    test_control_integration()
