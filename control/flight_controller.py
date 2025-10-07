"""
Flight Controller for Neuromorphic Vision-to-Control Pipeline

This module implements the control signal generation based on optical flow
from the neuromorphic vision system, following the approach from the Science
Robotics paper "Fully neuromorphic vision and control for autonomous drone flight".

The controller converts optical flow estimates to quadrotor control commands
for autonomous flight control.
"""

import torch
import numpy as np
import math
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from enum import Enum


class ControlMode(Enum):
    """Control modes for the flight controller."""
    HOVER = "hover"
    TRANSLATION = "translation"
    ROTATION = "rotation"
    COMBINED = "combined"


@dataclass
class ControlLimits:
    """Control limits and constraints for the quadrotor."""
    max_velocity: float = 2.0  # m/s
    max_angular_velocity: float = 1.0  # rad/s
    max_thrust: float = 1.0  # normalized thrust [0, 1]
    min_thrust: float = 0.1  # minimum thrust to maintain hover
    max_roll_pitch: float = 0.3  # rad (about 17 degrees)
    max_yaw_rate: float = 1.0  # rad/s


@dataclass
class QuadrotorState:
    """Current state of the quadrotor."""
    position: np.ndarray  # [x, y, z] in meters
    velocity: np.ndarray  # [vx, vy, vz] in m/s
    attitude: np.ndarray  # [roll, pitch, yaw] in radians
    angular_velocity: np.ndarray  # [wx, wy, wz] in rad/s
    thrust: float  # normalized thrust [0, 1]


@dataclass
class ControlCommand:
    """Control command for the quadrotor."""
    thrust: float  # normalized thrust [0, 1]
    roll_rate: float  # desired roll rate in rad/s
    pitch_rate: float  # desired pitch rate in rad/s
    yaw_rate: float  # desired yaw rate in rad/s
    mode: ControlMode
    timestamp: float


class OpticalFlowProcessor:
    """Processes optical flow data from the neuromorphic vision system."""
    
    def __init__(self, sensor_size: Tuple[int, int], focal_length: float = 208.0):
        """
        Initialize optical flow processor.
        
        Args:
            sensor_size: (height, width) of the event camera sensor
            focal_length: Focal length of the camera in pixels
        """
        self.sensor_size = sensor_size
        self.focal_length = focal_length
        self.height, self.width = sensor_size
        
        # Camera intrinsic parameters (from the paper)
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0
        
        # Optical flow history for temporal filtering
        self.flow_history = []
        self.max_history = 5
    
    def process_flow_vectors(self, flow_vectors: torch.Tensor) -> np.ndarray:
        """
        Process flow vectors from the SNN model.
        
        Args:
            flow_vectors: Flow vectors from the model [batch, 8, 1, 1]
            
        Returns:
            Processed optical flow as [fx, fy] in pixels/frame
        """
        # Convert to numpy and extract flow components
        flow_np = flow_vectors.detach().cpu().numpy()
        
        # The model outputs 8 flow components (4 corners of the image)
        # We use the center flow as the primary signal
        if flow_np.shape[1] >= 8:
            # Extract center flow (assuming indices 4,5 are center flow)
            fx = flow_np[0, 4, 0, 0]
            fy = flow_np[0, 5, 0, 0]
        else:
            # Fallback to first two components
            fx = flow_np[0, 0, 0, 0]
            fy = flow_np[0, 1, 0, 0]
        
        # Apply temporal filtering
        self.flow_history.append([fx, fy])
        if len(self.flow_history) > self.max_history:
            self.flow_history.pop(0)
        
        # Use median filtering for robustness
        flow_array = np.array(self.flow_history)
        fx_filtered = np.median(flow_array[:, 0])
        fy_filtered = np.median(flow_array[:, 1])
        
        return np.array([fx_filtered, fy_filtered])
    
    def flow_to_angular_velocity(self, flow: np.ndarray, altitude: float = 1.0) -> np.ndarray:
        """
        Convert optical flow to angular velocity.
        
        Args:
            flow: Optical flow [fx, fy] in pixels/frame
            altitude: Current altitude in meters
            
        Returns:
            Angular velocity [wx, wy, wz] in rad/s
        """
        fx, fy = flow
        
        # Convert pixel flow to angular velocity
        # This follows the approach from the paper
        wx = -fy / (self.focal_length * altitude)  # Roll rate
        wy = -fx / (self.focal_length * altitude)  # Pitch rate
        wz = 0.0  # Yaw rate (not directly from optical flow)
        
        return np.array([wx, wy, wz])
    
    def flow_to_velocity(self, flow: np.ndarray, altitude: float = 1.0) -> np.ndarray:
        """
        Convert optical flow to linear velocity.
        
        Args:
            flow: Optical flow [fx, fy] in pixels/frame
            altitude: Current altitude in meters
            
        Returns:
            Linear velocity [vx, vy, vz] in m/s
        """
        fx, fy = flow
        
        # Convert pixel flow to linear velocity
        # Scale by altitude and focal length
        vx = -fx * altitude / self.focal_length
        vy = -fy * altitude / self.focal_length
        vz = 0.0  # Vertical velocity not from optical flow
        
        return np.array([vx, vy, vz])


class PIDController:
    """PID controller for attitude and position control."""
    
    def __init__(self, kp: float = 1.0, ki: float = 0.0, kd: float = 0.1):
        """
        Initialize PID controller.
        
        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        
        self.integral = 0.0
        self.previous_error = 0.0
        self.dt = 1.0 / 30.0  # Assume 30 Hz control loop
    
    def update(self, error: float, dt: Optional[float] = None) -> float:
        """
        Update PID controller.
        
        Args:
            error: Current error
            dt: Time step (uses default if None)
            
        Returns:
            Control output
        """
        if dt is None:
            dt = self.dt
        
        # Proportional term
        p_term = self.kp * error
        
        # Integral term
        self.integral += error * dt
        i_term = self.ki * self.integral
        
        # Derivative term
        derivative = (error - self.previous_error) / dt
        d_term = self.kd * derivative
        
        # Update for next iteration
        self.previous_error = error
        
        # PID output
        output = p_term + i_term + d_term
        
        return output
    
    def reset(self):
        """Reset PID controller state."""
        self.integral = 0.0
        self.previous_error = 0.0


class FlightController:
    """Main flight controller for the neuromorphic vision-to-control pipeline."""
    
    def __init__(self, 
                 sensor_size: Tuple[int, int] = (180, 240),
                 focal_length: float = 208.0,
                 control_limits: Optional[ControlLimits] = None):
        """
        Initialize flight controller.
        
        Args:
            sensor_size: Event camera sensor size (height, width)
            focal_length: Camera focal length in pixels
            control_limits: Control limits and constraints
        """
        self.sensor_size = sensor_size
        self.focal_length = focal_length
        self.control_limits = control_limits or ControlLimits()
        
        # Initialize components
        self.flow_processor = OpticalFlowProcessor(sensor_size, focal_length)
        
        # PID controllers for different axes
        self.roll_controller = PIDController(kp=2.0, ki=0.1, kd=0.5)
        self.pitch_controller = PIDController(kp=2.0, ki=0.1, kd=0.5)
        self.yaw_controller = PIDController(kp=1.0, ki=0.0, kd=0.2)
        self.thrust_controller = PIDController(kp=1.5, ki=0.2, kd=0.3)
        
        # Desired state
        self.desired_position = np.array([0.0, 0.0, 1.0])  # Hover at 1m altitude
        self.desired_velocity = np.array([0.0, 0.0, 0.0])
        self.desired_yaw = 0.0
        
        # Current state
        self.current_state = QuadrotorState(
            position=np.array([0.0, 0.0, 1.0]),
            velocity=np.array([0.0, 0.0, 0.0]),
            attitude=np.array([0.0, 0.0, 0.0]),
            angular_velocity=np.array([0.0, 0.0, 0.0]),
            thrust=0.5
        )
        
        # Control mode
        self.control_mode = ControlMode.HOVER
        
        # Safety parameters
        self.emergency_landing = False
        self.landing_threshold = 0.1  # meters
        
    def update_state(self, state: QuadrotorState):
        """Update current quadrotor state."""
        self.current_state = state
    
    def set_desired_position(self, position: np.ndarray):
        """Set desired position for position control."""
        self.desired_position = position.copy()
        self.control_mode = ControlMode.TRANSLATION
    
    def set_desired_velocity(self, velocity: np.ndarray):
        """Set desired velocity for velocity control."""
        self.desired_velocity = velocity.copy()
        self.control_mode = ControlMode.TRANSLATION
    
    def set_desired_yaw(self, yaw: float):
        """Set desired yaw angle."""
        self.desired_yaw = yaw
        self.control_mode = ControlMode.ROTATION
    
    def set_control_mode(self, mode: ControlMode):
        """Set control mode."""
        self.control_mode = mode
    
    def process_optical_flow(self, flow_vectors: torch.Tensor) -> ControlCommand:
        """
        Process optical flow and generate control command.
        
        Args:
            flow_vectors: Optical flow vectors from SNN model
            
        Returns:
            Control command for the quadrotor
        """
        # Process optical flow
        flow = self.flow_processor.process_flow_vectors(flow_vectors)
        
        # Convert flow to velocities
        angular_velocity = self.flow_processor.flow_to_angular_velocity(
            flow, self.current_state.position[2]
        )
        linear_velocity = self.flow_processor.flow_to_velocity(
            flow, self.current_state.position[2]
        )
        
        # Generate control command based on mode
        if self.control_mode == ControlMode.HOVER:
            return self._hover_control(angular_velocity)
        elif self.control_mode == ControlMode.TRANSLATION:
            return self._translation_control(linear_velocity, angular_velocity)
        elif self.control_mode == ControlMode.ROTATION:
            return self._rotation_control(angular_velocity)
        elif self.control_mode == ControlMode.COMBINED:
            return self._combined_control(linear_velocity, angular_velocity)
        else:
            return self._hover_control(angular_velocity)
    
    def _hover_control(self, angular_velocity: np.ndarray) -> ControlCommand:
        """Generate hover control command."""
        # Use optical flow to maintain hover
        roll_rate = self._clamp(angular_velocity[0], -self.control_limits.max_angular_velocity, 
                               self.control_limits.max_angular_velocity)
        pitch_rate = self._clamp(angular_velocity[1], -self.control_limits.max_angular_velocity, 
                                self.control_limits.max_angular_velocity)
        yaw_rate = 0.0  # Maintain current yaw
        
        # Maintain hover thrust
        thrust = self.control_limits.min_thrust + 0.1  # Slight increase for stability
        
        return ControlCommand(
            thrust=thrust,
            roll_rate=roll_rate,
            pitch_rate=pitch_rate,
            yaw_rate=yaw_rate,
            mode=ControlMode.HOVER,
            timestamp=time.time()
        )
    
    def _translation_control(self, linear_velocity: np.ndarray, 
                           angular_velocity: np.ndarray) -> ControlCommand:
        """Generate translation control command."""
        # Position error
        position_error = self.desired_position - self.current_state.position
        
        # Velocity error
        velocity_error = self.desired_velocity - self.current_state.velocity
        
        # Use optical flow for fine-tuning
        flow_roll_rate = angular_velocity[0]
        flow_pitch_rate = angular_velocity[1]
        
        # Combine position control with optical flow
        roll_rate = self._clamp(
            flow_roll_rate + 0.5 * position_error[1], 
            -self.control_limits.max_angular_velocity, 
            self.control_limits.max_angular_velocity
        )
        pitch_rate = self._clamp(
            flow_pitch_rate + 0.5 * position_error[0], 
            -self.control_limits.max_angular_velocity, 
            self.control_limits.max_angular_velocity
        )
        
        # Yaw control
        yaw_error = self.desired_yaw - self.current_state.attitude[2]
        yaw_rate = self.yaw_controller.update(yaw_error)
        yaw_rate = self._clamp(yaw_rate, -self.control_limits.max_yaw_rate, 
                              self.control_limits.max_yaw_rate)
        
        # Thrust control based on altitude
        altitude_error = self.desired_position[2] - self.current_state.position[2]
        thrust_adjustment = self.thrust_controller.update(altitude_error)
        thrust = self.control_limits.min_thrust + thrust_adjustment
        thrust = self._clamp(thrust, self.control_limits.min_thrust, 
                           self.control_limits.max_thrust)
        
        return ControlCommand(
            thrust=thrust,
            roll_rate=roll_rate,
            pitch_rate=pitch_rate,
            yaw_rate=yaw_rate,
            mode=ControlMode.TRANSLATION,
            timestamp=time.time()
        )
    
    def _rotation_control(self, angular_velocity: np.ndarray) -> ControlCommand:
        """Generate rotation control command."""
        # Use optical flow for rotation control
        roll_rate = self._clamp(angular_velocity[0], -self.control_limits.max_angular_velocity, 
                               self.control_limits.max_angular_velocity)
        pitch_rate = self._clamp(angular_velocity[1], -self.control_limits.max_angular_velocity, 
                                self.control_limits.max_angular_velocity)
        
        # Yaw control
        yaw_error = self.desired_yaw - self.current_state.attitude[2]
        yaw_rate = self.yaw_controller.update(yaw_error)
        yaw_rate = self._clamp(yaw_rate, -self.control_limits.max_yaw_rate, 
                              self.control_limits.max_yaw_rate)
        
        # Maintain altitude
        thrust = self.control_limits.min_thrust + 0.1
        
        return ControlCommand(
            thrust=thrust,
            roll_rate=roll_rate,
            pitch_rate=pitch_rate,
            yaw_rate=yaw_rate,
            mode=ControlMode.ROTATION,
            timestamp=time.time()
        )
    
    def _combined_control(self, linear_velocity: np.ndarray, 
                         angular_velocity: np.ndarray) -> ControlCommand:
        """Generate combined control command."""
        # Combine translation and rotation control
        translation_cmd = self._translation_control(linear_velocity, angular_velocity)
        rotation_cmd = self._rotation_control(angular_velocity)
        
        # Weighted combination
        alpha = 0.7  # Weight for translation
        beta = 0.3   # Weight for rotation
        
        roll_rate = alpha * translation_cmd.roll_rate + beta * rotation_cmd.roll_rate
        pitch_rate = alpha * translation_cmd.pitch_rate + beta * rotation_cmd.pitch_rate
        yaw_rate = alpha * translation_cmd.yaw_rate + beta * rotation_cmd.yaw_rate
        thrust = alpha * translation_cmd.thrust + beta * rotation_cmd.thrust
        
        return ControlCommand(
            thrust=thrust,
            roll_rate=roll_rate,
            pitch_rate=pitch_rate,
            yaw_rate=yaw_rate,
            mode=ControlMode.COMBINED,
            timestamp=time.time()
        )
    
    def _clamp(self, value: float, min_val: float, max_val: float) -> float:
        """Clamp value between min and max."""
        return max(min_val, min(max_val, value))
    
    def emergency_land(self):
        """Initiate emergency landing."""
        self.emergency_landing = True
        self.desired_position[2] = 0.0  # Land at ground level
        self.control_mode = ControlMode.TRANSLATION
    
    def is_landed(self) -> bool:
        """Check if quadrotor has landed."""
        return (self.current_state.position[2] < self.landing_threshold and 
                abs(self.current_state.velocity[2]) < 0.1)
    
    def reset_controllers(self):
        """Reset all PID controllers."""
        self.roll_controller.reset()
        self.pitch_controller.reset()
        self.yaw_controller.reset()
        self.thrust_controller.reset()
    
    def get_control_summary(self) -> Dict:
        """Get summary of current control state."""
        return {
            "control_mode": self.control_mode.value,
            "desired_position": self.desired_position.tolist(),
            "desired_velocity": self.desired_velocity.tolist(),
            "desired_yaw": self.desired_yaw,
            "current_position": self.current_state.position.tolist(),
            "current_velocity": self.current_state.velocity.tolist(),
            "current_attitude": self.current_state.attitude.tolist(),
            "emergency_landing": self.emergency_landing,
            "is_landed": self.is_landed()
        }


class ControlSignalGenerator:
    """Generates control signals for different flight scenarios."""
    
    def __init__(self, flight_controller: FlightController):
        """
        Initialize control signal generator.
        
        Args:
            flight_controller: Flight controller instance
        """
        self.flight_controller = flight_controller
        self.scenario_commands = []
        self.current_scenario = 0
    
    def add_hover_scenario(self, duration: float = 10.0):
        """Add hover scenario."""
        self.scenario_commands.append({
            "type": "hover",
            "duration": duration,
            "description": "Maintain hover position"
        })
    
    def add_translation_scenario(self, target_position: np.ndarray, 
                                duration: float = 5.0):
        """Add translation scenario."""
        self.scenario_commands.append({
            "type": "translation",
            "target_position": target_position,
            "duration": duration,
            "description": f"Move to position {target_position}"
        })
    
    def add_rotation_scenario(self, target_yaw: float, duration: float = 3.0):
        """Add rotation scenario."""
        self.scenario_commands.append({
            "type": "rotation",
            "target_yaw": target_yaw,
            "duration": duration,
            "description": f"Rotate to yaw {target_yaw}"
        })
    
    def add_landing_scenario(self):
        """Add landing scenario."""
        self.scenario_commands.append({
            "type": "landing",
            "target_position": np.array([0.0, 0.0, 0.0]),
            "duration": 5.0,
            "description": "Land at origin"
        })
    
    def generate_control_sequence(self, flow_vectors: torch.Tensor, 
                                 scenario_time: float) -> ControlCommand:
        """
        Generate control sequence based on current scenario.
        
        Args:
            flow_vectors: Optical flow vectors from SNN model
            scenario_time: Time elapsed in current scenario
            
        Returns:
            Control command for current scenario
        """
        if not self.scenario_commands:
            return self.flight_controller.process_optical_flow(flow_vectors)
        
        current_scenario = self.scenario_commands[self.current_scenario]
        scenario_type = current_scenario["type"]
        
        if scenario_type == "hover":
            self.flight_controller.set_control_mode(ControlMode.HOVER)
            
        elif scenario_type == "translation":
            target_pos = current_scenario["target_position"]
            self.flight_controller.set_desired_position(target_pos)
            self.flight_controller.set_control_mode(ControlMode.TRANSLATION)
            
        elif scenario_type == "rotation":
            target_yaw = current_scenario["target_yaw"]
            self.flight_controller.set_desired_yaw(target_yaw)
            self.flight_controller.set_control_mode(ControlMode.ROTATION)
            
        elif scenario_type == "landing":
            self.flight_controller.emergency_land()
        
        # Generate control command
        return self.flight_controller.process_optical_flow(flow_vectors)
    
    def next_scenario(self):
        """Move to next scenario."""
        if self.current_scenario < len(self.scenario_commands) - 1:
            self.current_scenario += 1
        else:
            self.current_scenario = 0  # Loop back to first scenario
    
    def get_scenario_info(self) -> Dict:
        """Get information about current scenario."""
        if not self.scenario_commands:
            return {"current_scenario": 0, "total_scenarios": 0, "description": "No scenarios"}
        
        current = self.scenario_commands[self.current_scenario]
        return {
            "current_scenario": self.current_scenario,
            "total_scenarios": len(self.scenario_commands),
            "type": current["type"],
            "description": current["description"],
            "duration": current.get("duration", 0.0)
        }


# Example usage and testing functions
def create_test_flight_controller() -> FlightController:
    """Create a test flight controller."""
    return FlightController(
        sensor_size=(180, 240),
        focal_length=208.0,
        control_limits=ControlLimits(
            max_velocity=2.0,
            max_angular_velocity=1.0,
            max_thrust=1.0,
            min_thrust=0.1,
            max_roll_pitch=0.3,
            max_yaw_rate=1.0
        )
    )


def test_control_signal_generation():
    """Test control signal generation."""
    # Create flight controller
    controller = create_test_flight_controller()
    
    # Create control signal generator
    generator = ControlSignalGenerator(controller)
    
    # Add test scenarios
    generator.add_hover_scenario(duration=5.0)
    generator.add_translation_scenario(np.array([1.0, 0.0, 1.5]), duration=3.0)
    generator.add_rotation_scenario(target_yaw=math.pi/2, duration=2.0)
    generator.add_landing_scenario()
    
    # Simulate optical flow input
    flow_vectors = torch.randn(1, 8, 1, 1)
    
    # Test control generation
    for i in range(10):
        scenario_time = i * 0.1  # 10 Hz control loop
        control_cmd = generator.generate_control_sequence(flow_vectors, scenario_time)
        
        print(f"Step {i}: {control_cmd.mode.value}")
        print(f"  Thrust: {control_cmd.thrust:.3f}")
        print(f"  Roll rate: {control_cmd.roll_rate:.3f}")
        print(f"  Pitch rate: {control_cmd.pitch_rate:.3f}")
        print(f"  Yaw rate: {control_cmd.yaw_rate:.3f}")
        print()


if __name__ == "__main__":
    import time
    test_control_signal_generation()
