#!/usr/bin/env python3
"""
Real-time Control Script for Neuromorphic Vision-to-Control Pipeline

This script demonstrates the complete vision-to-control pipeline in real-time,
showing how optical flow from the neuromorphic vision system is converted to
quadrotor control commands for autonomous flight.

Usage:
    python scripts/run_realtime_control.py --config configs/realtime_control.yml
    python scripts/run_realtime_control.py --model models/trained_model.pth --mode hover
    python scripts/run_realtime_control.py --simulate --scenario test_flight
"""

import argparse
import time
import logging
import signal
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from control.control_integration import ControlIntegration, ControlConfig
from control.flight_controller import ControlCommand, QuadrotorState, ControlMode
from control.control_signal_recorder import ControlSignalRecorder
from scripts.deploy_realtime import RealTimeInference
from utils.utils import load_model


class RealTimeControlDemo:
    """Real-time control demonstration."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize real-time control demo.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.control_integration = None
        self.recorder = ControlSignalRecorder(max_records=1000)
        self.is_running = False
        self.emergency_stop = False
        
        # Performance monitoring
        self.start_time = None
        self.command_count = 0
        self.flow_count = 0
        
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
            "velocity": []
        }
        
        # Set up signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)
    
    def initialize(self):
        """Initialize the control system."""
        try:
            # Create control configuration
            control_config = ControlConfig(
                model_path=self.config.get("model_path", "models/trained_model.pth"),
                model_type=self.config.get("model_type", "SpikingRec4ptNet"),
                device=self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
                control_frequency=self.config.get("control_frequency", 30.0),
                vision_frequency=self.config.get("vision_frequency", 30.0),
                sensor_size=tuple(self.config.get("sensor_size", [180, 240])),
                focal_length=self.config.get("focal_length", 208.0),
                max_velocity=self.config.get("max_velocity", 2.0),
                max_angular_velocity=self.config.get("max_angular_velocity", 1.0),
                max_thrust=self.config.get("max_thrust", 1.0),
                min_thrust=self.config.get("min_thrust", 0.1)
            )
            
            # Create control integration
            self.control_integration = ControlIntegration(control_config)
            
            # Set up callbacks
            self.control_integration.set_control_callback(self._control_callback)
            self.control_integration.set_state_callback(self._state_callback)
            self.control_integration.set_error_callback(self._error_callback)
            
            self.logger.info("Control system initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize control system: {e}")
            raise
    
    def start(self):
        """Start the real-time control system."""
        if self.is_running:
            self.logger.warning("Control system is already running")
            return
        
        try:
            # Start control integration
            self.control_integration.start()
            
            # Start visualization if enabled
            if self.config.get("visualize", True):
                self._start_visualization()
            
            self.is_running = True
            self.start_time = time.time()
            
            self.logger.info("Real-time control system started")
            
        except Exception as e:
            self.logger.error(f"Failed to start control system: {e}")
            raise
    
    def stop(self):
        """Stop the real-time control system."""
        if not self.is_running:
            return
        
        self.is_running = False
        self.emergency_stop = True
        
        # Stop control integration
        if self.control_integration:
            self.control_integration.stop()
        
        # Stop visualization
        if self.animation:
            self.animation.event_source.stop()
        
        # Save control records
        if self.config.get("save_records", True):
            self._save_control_records()
        
        self.logger.info("Real-time control system stopped")
    
    def run_simulation(self, duration: float = 30.0):
        """Run simulation for specified duration."""
        if not self.is_running:
            self.start()
        
        self.logger.info(f"Running simulation for {duration} seconds...")
        
        # Simulate quadrotor state updates
        state = QuadrotorState(
            position=np.array([0.0, 0.0, 1.0]),
            velocity=np.array([0.0, 0.0, 0.0]),
            attitude=np.array([0.0, 0.0, 0.0]),
            angular_velocity=np.array([0.0, 0.0, 0.0]),
            thrust=0.5
        )
        
        # Simulate vision data
        start_time = time.time()
        while time.time() - start_time < duration and self.is_running:
            # Update quadrotor state
            self.control_integration.update_quadrotor_state(state)
            
            # Simulate vision data
            event_data = self._generate_simulated_vision_data()
            self.control_integration.process_vision_data(event_data)
            
            # Update state based on control commands
            if self.control_integration.current_command:
                state = self._update_quadrotor_state(state, self.control_integration.current_command)
            
            time.sleep(1.0 / self.config.get("simulation_frequency", 30.0))
        
        self.logger.info("Simulation completed")
    
    def _generate_simulated_vision_data(self) -> Dict[str, torch.Tensor]:
        """Generate simulated vision data."""
        # Create simulated event data
        batch_size = 1
        channels = 2
        height, width = self.config.get("sensor_size", [180, 240])
        
        # Simulate optical flow with some noise
        flow_noise = np.random.normal(0, 0.1, (batch_size, 8, 1, 1))
        flow_vectors = torch.tensor(flow_noise, dtype=torch.float32)
        
        # Create input tensor
        input_tensor = torch.randn(batch_size, channels, height, width)
        
        return {
            "net_input": input_tensor,
            "flow_vectors": flow_vectors
        }
    
    def _update_quadrotor_state(self, state: QuadrotorState, command: ControlCommand) -> QuadrotorState:
        """Update quadrotor state based on control command."""
        dt = 1.0 / self.config.get("simulation_frequency", 30.0)
        
        # Simple state update (in practice, you'd use a more sophisticated dynamics model)
        new_state = QuadrotorState(
            position=state.position.copy(),
            velocity=state.velocity.copy(),
            attitude=state.attitude.copy(),
            angular_velocity=state.angular_velocity.copy(),
            thrust=command.thrust
        )
        
        # Update attitude based on angular rates
        new_state.attitude[0] += command.roll_rate * dt  # Roll
        new_state.attitude[1] += command.pitch_rate * dt  # Pitch
        new_state.attitude[2] += command.yaw_rate * dt  # Yaw
        
        # Update angular velocity
        new_state.angular_velocity[0] = command.roll_rate
        new_state.angular_velocity[1] = command.pitch_rate
        new_state.angular_velocity[2] = command.yaw_rate
        
        # Update velocity based on attitude and thrust
        thrust_force = command.thrust * 9.81  # Convert to force
        gravity = np.array([0.0, 0.0, -9.81])
        
        # Simple velocity update (ignoring complex aerodynamics)
        new_state.velocity += (gravity + thrust_force * np.array([0.0, 0.0, 1.0])) * dt
        
        # Update position
        new_state.position += new_state.velocity * dt
        
        return new_state
    
    def _control_callback(self, command: ControlCommand):
        """Handle control command callback."""
        self.command_count += 1
        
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
        
        if self.control_integration:
            state = self.control_integration.flight_controller.current_state
            self.plot_data["position"].append(state.position.copy())
            self.plot_data["velocity"].append(state.velocity.copy())
        
        # Keep only recent data
        max_points = 1000
        for key in self.plot_data:
            if len(self.plot_data[key]) > max_points:
                self.plot_data[key] = self.plot_data[key][-max_points:]
        
        self.logger.debug(f"Control command: {command.mode.value} - "
                         f"T:{command.thrust:.3f} "
                         f"R:{command.roll_rate:.3f} "
                         f"P:{command.pitch_rate:.3f} "
                         f"Y:{command.yaw_rate:.3f}")
    
    def _state_callback(self, state: QuadrotorState):
        """Handle state update callback."""
        self.logger.debug(f"State update: pos={state.position}, vel={state.velocity}")
    
    def _error_callback(self, error: str):
        """Handle error callback."""
        self.logger.error(f"Control error: {error}")
        self.emergency_stop = True
    
    def _start_visualization(self):
        """Start real-time visualization."""
        try:
            self.fig, self.ax = plt.subplots(2, 2, figsize=(12, 8))
            self.fig.suptitle("Real-time Control Visualization")
            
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
    
    def _save_control_records(self):
        """Save control records to file."""
        try:
            timestamp = int(time.time())
            filename = f"control_records_{timestamp}.json"
            self.recorder.save_records(filename)
            self.logger.info(f"Control records saved to {filename}")
        except Exception as e:
            self.logger.error(f"Failed to save control records: {e}")
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        if not self.start_time:
            return {}
        
        current_time = time.time()
        total_time = current_time - self.start_time
        
        return {
            "total_time": total_time,
            "command_count": self.command_count,
            "flow_count": self.flow_count,
            "command_frequency": self.command_count / total_time if total_time > 0 else 0,
            "flow_frequency": self.flow_count / total_time if total_time > 0 else 0,
            "control_integration_stats": self.control_integration.get_performance_stats() if self.control_integration else {}
        }


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"Error loading config from {config_path}: {e}")
        return {}


def create_default_config() -> Dict[str, Any]:
    """Create default configuration."""
    return {
        "model_path": "models/trained_model.pth",
        "model_type": "SpikingRec4ptNet",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "control_frequency": 30.0,
        "vision_frequency": 30.0,
        "simulation_frequency": 30.0,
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
    parser = argparse.ArgumentParser(description="Real-time Control Demo")
    
    parser.add_argument("--config", type=str, help="Configuration file path")
    parser.add_argument("--model", type=str, help="Model file path")
    parser.add_argument("--mode", type=str, choices=["hover", "translation", "rotation"], 
                       default="hover", help="Control mode")
    parser.add_argument("--simulate", action="store_true", help="Run simulation")
    parser.add_argument("--duration", type=float, default=30.0, help="Simulation duration")
    parser.add_argument("--scenario", type=str, help="Flight scenario")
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
        config = load_config(args.config)
    else:
        config = create_default_config()
    
    # Override with command line arguments
    if args.model:
        config["model_path"] = args.model
    if args.visualize:
        config["visualize"] = True
    if args.save_records:
        config["save_records"] = True
    
    # Create and run demo
    demo = RealTimeControlDemo(config)
    
    try:
        # Initialize
        demo.initialize()
        
        if args.simulate:
            # Run simulation
            demo.start()
            demo.run_simulation(duration=args.duration)
        else:
            # Run interactive mode
            demo.start()
            print("Real-time control system started. Press Ctrl+C to stop.")
            
            try:
                while demo.is_running:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\nShutting down...")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    finally:
        demo.stop()
        
        # Print performance stats
        stats = demo.get_performance_stats()
        print(f"\nPerformance Statistics:")
        print(f"  Total time: {stats.get('total_time', 0):.2f} seconds")
        print(f"  Commands generated: {stats.get('command_count', 0)}")
        print(f"  Command frequency: {stats.get('command_frequency', 0):.2f} Hz")
        print(f"  Flow updates: {stats.get('flow_count', 0)}")
        print(f"  Flow frequency: {stats.get('flow_frequency', 0):.2f} Hz")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
