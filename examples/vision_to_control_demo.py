#!/usr/bin/env python3
"""
Vision-to-Control Pipeline Demo

This script demonstrates the complete neuromorphic vision-to-control pipeline,
showing how event camera data is processed through the SNN to generate
quadrotor control commands for autonomous flight.

The demo includes:
1. Event data simulation
2. SNN model inference
3. Optical flow processing
4. Control signal generation
5. Real-time visualization
6. Performance analysis

Usage:
    python examples/vision_to_control_demo.py --mode hover
    python examples/vision_to_control_demo.py --mode translation --target [1,0,1.5]
    python examples/vision_to_control_demo.py --simulate --duration 30
"""

import argparse
import time
import logging
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from control.flight_controller import (
    FlightController, ControlCommand, QuadrotorState, ControlMode, ControlLimits
)
from control.control_integration import ControlIntegration, ControlConfig
from control.control_signal_recorder import ControlSignalRecorder
from models.model import SpikingRec4ptNet, LoihiRec4ptNet
from utils.utils import load_model


class VisionToControlDemo:
    """Complete vision-to-control pipeline demonstration."""
    
    def __init__(self, config: dict):
        """
        Initialize the demo.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.flight_controller = None
        self.control_integration = None
        self.recorder = ControlSignalRecorder(max_records=1000)
        
        # Demo state
        self.is_running = False
        self.start_time = None
        self.current_step = 0
        
        # Performance tracking
        self.performance_stats = {
            "total_steps": 0,
            "inference_times": [],
            "control_times": [],
            "total_time": 0.0
        }
        
        # Visualization
        self.fig = None
        self.ax = None
        self.animation = None
        self.plot_data = {
            "time": [],
            "thrust": [],
            "roll_rate": [],
            "pitch_rate": [],
            "yaw_rate": [],
            "position": [],
            "velocity": [],
            "flow": []
        }
    
    def initialize(self):
        """Initialize the demo components."""
        try:
            # Initialize flight controller
            self._init_flight_controller()
            
            # Initialize control integration
            self._init_control_integration()
            
            self.logger.info("Demo initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize demo: {e}")
            raise
    
    def _init_flight_controller(self):
        """Initialize the flight controller."""
        control_limits = ControlLimits(
            max_velocity=self.config.get("max_velocity", 2.0),
            max_angular_velocity=self.config.get("max_angular_velocity", 1.0),
            max_thrust=self.config.get("max_thrust", 1.0),
            min_thrust=self.config.get("min_thrust", 0.1)
        )
        
        self.flight_controller = FlightController(
            sensor_size=tuple(self.config.get("sensor_size", [180, 240])),
            focal_length=self.config.get("focal_length", 208.0),
            control_limits=control_limits
        )
        
        self.logger.info("Flight controller initialized")
    
    def _init_control_integration(self):
        """Initialize the control integration."""
        control_config = ControlConfig(
            model_path=self.config.get("model_path", "bdb218cfc8974d1db5731179122d536c"),  # Use downloaded model run_id
            model_type=self.config.get("model_type", "SplitLoihiRec4ptNet"),
            device=self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
            control_frequency=self.config.get("control_frequency", 30.0),
            vision_frequency=self.config.get("vision_frequency", 30.0),
            sensor_size=tuple(self.config.get("sensor_size", [180, 240])),
            focal_length=self.config.get("focal_length", 208.0)
        )
        
        self.control_integration = ControlIntegration(control_config)
        
        # Set up callbacks
        self.control_integration.set_control_callback(self._control_callback)
        self.control_integration.set_state_callback(self._state_callback)
        self.control_integration.set_error_callback(self._error_callback)
        
        self.logger.info("Control integration initialized")
    
    def run_demo(self, mode: str = "hover", duration: float = 30.0, 
                 target_position: Optional[np.ndarray] = None):
        """
        Run the vision-to-control demo.
        
        Args:
            mode: Control mode ("hover", "translation", "rotation")
            duration: Demo duration in seconds
            target_position: Target position for translation mode
        """
        if self.is_running:
            self.logger.warning("Demo is already running")
            return
        
        try:
            # Start demo
            self.start_time = time.time()
            self.is_running = True
            self.current_step = 0
            
            # Set control mode
            if mode == "hover":
                self.flight_controller.set_control_mode(ControlMode.HOVER)
            elif mode == "translation":
                if target_position is not None:
                    self.flight_controller.set_desired_position(target_position)
                self.flight_controller.set_control_mode(ControlMode.TRANSLATION)
            elif mode == "rotation":
                self.flight_controller.set_control_mode(ControlMode.ROTATION)
            
            # Start control integration
            self.control_integration.start()
            
            # Start visualization
            if self.config.get("visualize", True):
                self._start_visualization()
            
            self.logger.info(f"Demo started in {mode} mode for {duration} seconds")
            
            # Run demo loop
            self._run_demo_loop(duration)
            
        except Exception as e:
            self.logger.error(f"Demo failed: {e}")
            raise
        finally:
            self.stop_demo()
    
    def _run_demo_loop(self, duration: float):
        """Run the main demo loop."""
        start_time = time.time()
        
        while time.time() - start_time < duration and self.is_running:
            loop_start = time.time()
            
            # Generate simulated vision data
            vision_data = self._generate_vision_data()
            
            # Process vision data
            self.control_integration.process_vision_data(vision_data)
            
            # Update performance stats
            loop_time = time.time() - loop_start
            self.performance_stats["total_steps"] += 1
            self.performance_stats["total_time"] += loop_time
            
            # Sleep to maintain frequency
            target_dt = 1.0 / self.config.get("demo_frequency", 30.0)
            sleep_time = max(0, target_dt - loop_time)
            time.sleep(sleep_time)
            
            self.current_step += 1
    
    def _generate_vision_data(self) -> dict:
        """Generate simulated vision data."""
        # Create simulated event data
        batch_size = 1
        channels = 2
        height, width = self.config.get("sensor_size", [180, 240])
        
        # Simulate optical flow with some dynamics
        t = self.current_step * 0.033  # 30 Hz
        
        # Add some sinusoidal motion
        flow_x = 0.1 * np.sin(t * 0.5)
        flow_y = 0.1 * np.cos(t * 0.3)
        
        # Add noise
        noise_x = np.random.normal(0, 0.05)
        noise_y = np.random.normal(0, 0.05)
        
        # Create flow vectors (8 components for 4 corners)
        flow_vectors = np.array([
            flow_x + noise_x, flow_y + noise_y,  # Corner 1
            flow_x + noise_x, flow_y + noise_y,  # Corner 2
            flow_x + noise_x, flow_y + noise_y,  # Corner 3
            flow_x + noise_x, flow_y + noise_y   # Corner 4
        ]).reshape(1, 8, 1, 1)
        
        # Create input tensor
        input_tensor = torch.randn(batch_size, channels, height, width)
        
        return {
            "net_input": input_tensor,
            "flow_vectors": torch.tensor(flow_vectors, dtype=torch.float32)
        }
    
    def _control_callback(self, command: ControlCommand):
        """Handle control command callback."""
        # Record control command
        if self.control_integration:
            current_state = self.control_integration.flight_controller.current_state
            self.recorder.record_control_command(command, current_state)
        
        # Update plot data
        current_time = time.time() - self.start_time if self.start_time else 0.0
        self.plot_data["time"].append(current_time)
        self.plot_data["thrust"].append(command.thrust)
        self.plot_data["roll_rate"].append(command.roll_rate)
        self.plot_data["pitch_rate"].append(command.pitch_rate)
        self.plot_data["yaw_rate"].append(command.yaw_rate)
        
        # Keep only recent data
        max_points = 1000
        for key in self.plot_data:
            if len(self.plot_data[key]) > max_points:
                self.plot_data[key] = self.plot_data[key][-max_points:]
        
        self.logger.debug(f"Control: {command.mode.value} - "
                         f"T:{command.thrust:.3f} "
                         f"R:{command.roll_rate:.3f} "
                         f"P:{command.pitch_rate:.3f} "
                         f"Y:{command.yaw_rate:.3f}")
    
    def _state_callback(self, state: QuadrotorState):
        """Handle state update callback."""
        # Update plot data
        self.plot_data["position"].append(state.position.copy())
        self.plot_data["velocity"].append(state.velocity.copy())
        
        self.logger.debug(f"State: pos={state.position}, vel={state.velocity}")
    
    def _error_callback(self, error: str):
        """Handle error callback."""
        self.logger.error(f"Control error: {error}")
        self.is_running = False
    
    def _start_visualization(self):
        """Start real-time visualization."""
        try:
            self.fig, self.ax = plt.subplots(2, 2, figsize=(15, 10))
            self.fig.suptitle("Vision-to-Control Pipeline Demo")
            
            # Set up subplots
            self.ax[0, 0].set_title("Control Commands")
            self.ax[0, 0].set_xlabel("Time (s)")
            self.ax[0, 0].set_ylabel("Value")
            
            self.ax[0, 1].set_title("Position")
            self.ax[0, 1].set_xlabel("Time (s)")
            self.ax[0, 1].set_ylabel("Position (m)")
            
            self.ax[1, 0].set_title("Velocity")
            self.ax[1, 0].set_xlabel("Time (s)")
            self.ax[1, 0].set_ylabel("Velocity (m/s)")
            
            self.ax[1, 1].set_title("3D Trajectory")
            self.ax[1, 1].set_xlabel("X (m)")
            self.ax[1, 1].set_ylabel("Y (m)")
            self.ax[1, 1].set_zlabel("Z (m)")
            
            # Start animation
            self.animation = FuncAnimation(
                self.fig, self._update_plot, interval=100, blit=False
            )
            
            plt.show(block=False)
            
        except Exception as e:
            self.logger.error(f"Failed to start visualization: {e}")
    
    def _update_plot(self, frame):
        """Update the plot."""
        if not self.plot_data["time"]:
            return
        
        # Clear axes
        for ax in self.ax.flat:
            ax.clear()
        
        # Plot control commands
        if len(self.plot_data["time"]) > 1:
            time_data = self.plot_data["time"]
            
            # Control commands
            self.ax[0, 0].plot(time_data, self.plot_data["thrust"], label="Thrust", color="red")
            self.ax[0, 0].plot(time_data, self.plot_data["roll_rate"], label="Roll Rate", color="blue")
            self.ax[0, 0].plot(time_data, self.plot_data["pitch_rate"], label="Pitch Rate", color="green")
            self.ax[0, 0].plot(time_data, self.plot_data["yaw_rate"], label="Yaw Rate", color="orange")
            self.ax[0, 0].set_title("Control Commands")
            self.ax[0, 0].legend()
            self.ax[0, 0].grid(True)
            
            # Position
            if self.plot_data["position"]:
                pos_data = np.array(self.plot_data["position"])
                self.ax[0, 1].plot(time_data, pos_data[:, 0], label="X", color="red")
                self.ax[0, 1].plot(time_data, pos_data[:, 1], label="Y", color="green")
                self.ax[0, 1].plot(time_data, pos_data[:, 2], label="Z", color="blue")
                self.ax[0, 1].set_title("Position")
                self.ax[0, 1].legend()
                self.ax[0, 1].grid(True)
            
            # Velocity
            if self.plot_data["velocity"]:
                vel_data = np.array(self.plot_data["velocity"])
                self.ax[1, 0].plot(time_data, vel_data[:, 0], label="VX", color="red")
                self.ax[1, 0].plot(time_data, vel_data[:, 1], label="VY", color="green")
                self.ax[1, 0].plot(time_data, vel_data[:, 2], label="VZ", color="blue")
                self.ax[1, 0].set_title("Velocity")
                self.ax[1, 0].legend()
                self.ax[1, 0].grid(True)
            
            # 3D trajectory
            if self.plot_data["position"]:
                pos_data = np.array(self.plot_data["position"])
                self.ax[1, 1].plot(pos_data[:, 0], pos_data[:, 1], pos_data[:, 2], 
                                  color="blue", linewidth=2)
                self.ax[1, 1].scatter(pos_data[-1, 0], pos_data[-1, 1], pos_data[-1, 2], 
                                    color="red", s=100, label="Current")
                self.ax[1, 1].set_title("3D Trajectory")
                self.ax[1, 1].legend()
    
    def stop_demo(self):
        """Stop the demo."""
        if not self.is_running:
            return
        
        self.is_running = False
        
        # Stop control integration
        if self.control_integration:
            self.control_integration.stop()
        
        # Stop visualization
        if self.animation:
            self.animation.event_source.stop()
        
        # Save records
        if self.config.get("save_records", True):
            self._save_records()
        
        self.logger.info("Demo stopped")
    
    def _save_records(self):
        """Save control records."""
        try:
            timestamp = int(time.time())
            filename = f"demo_records_{timestamp}.json"
            self.recorder.save_records(filename)
            self.logger.info(f"Demo records saved to {filename}")
        except Exception as e:
            self.logger.error(f"Failed to save records: {e}")
    
    def get_performance_stats(self) -> dict:
        """Get performance statistics."""
        if not self.start_time:
            return {}
        
        current_time = time.time()
        total_time = current_time - self.start_time
        
        return {
            "total_time": total_time,
            "total_steps": self.performance_stats["total_steps"],
            "frequency": self.performance_stats["total_steps"] / total_time if total_time > 0 else 0,
            "avg_step_time": self.performance_stats["total_time"] / self.performance_stats["total_steps"] 
                           if self.performance_stats["total_steps"] > 0 else 0,
            "control_integration_stats": self.control_integration.get_performance_stats() 
                                       if self.control_integration else {}
        }


def create_demo_config() -> dict:
    """Create default demo configuration."""
    return {
        "model_path": "bdb218cfc8974d1db5731179122d536c",  # Use downloaded model run_id
        "model_type": "SplitLoihiRec4ptNet",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "control_frequency": 30.0,
        "vision_frequency": 30.0,
        "demo_frequency": 30.0,
        "sensor_size": [180, 240],
        "focal_length": 208.0,
        "max_velocity": 2.0,
        "max_angular_velocity": 1.0,
        "max_thrust": 1.0,
        "min_thrust": 0.1,
        "visualize": True,
        "save_records": True
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Vision-to-Control Pipeline Demo")
    
    parser.add_argument("--mode", type=str, choices=["hover", "translation", "rotation"], 
                       default="hover", help="Control mode")
    parser.add_argument("--duration", type=float, default=30.0, help="Demo duration in seconds")
    parser.add_argument("--target", type=float, nargs=3, help="Target position [x, y, z]")
    parser.add_argument("--config", type=str, help="Configuration file")
    parser.add_argument("--visualize", action="store_true", help="Enable visualization")
    parser.add_argument("--save-records", action="store_true", help="Save control records")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Set up logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load configuration
    if args.config:
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = create_demo_config()
    
    # Override with command line arguments
    if args.visualize:
        config["visualize"] = True
    if args.save_records:
        config["save_records"] = True
    
    # Parse target position
    target_position = None
    if args.target:
        target_position = np.array(args.target)
    
    # Create and run demo
    demo = VisionToControlDemo(config)
    
    try:
        # Initialize
        demo.initialize()
        
        # Run demo
        demo.run_demo(
            mode=args.mode,
            duration=args.duration,
            target_position=target_position
        )
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Demo failed: {e}")
        return 1
    finally:
        demo.stop_demo()
        
        # Print performance stats
        stats = demo.get_performance_stats()
        print(f"\nDemo Performance Statistics:")
        print(f"  Total time: {stats.get('total_time', 0):.2f} seconds")
        print(f"  Total steps: {stats.get('total_steps', 0)}")
        print(f"  Frequency: {stats.get('frequency', 0):.2f} Hz")
        print(f"  Average step time: {stats.get('avg_step_time', 0)*1000:.2f} ms")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
