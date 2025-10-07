# Control System for Neuromorphic Vision-to-Control Pipeline

This directory contains the control system implementation for the neuromorphic vision-to-control pipeline, which converts optical flow from event cameras into quadrotor control commands for autonomous flight.

## Overview

The control system implements the approach from the Science Robotics paper "Fully neuromorphic vision and control for autonomous drone flight" (arXiv:2303.08778), providing:

- **Real-time control signal generation** from optical flow
- **Multiple control modes** (hover, translation, rotation, combined)
- **Safety monitoring** and emergency procedures
- **Performance optimization** for different hardware platforms
- **Comprehensive logging** and analysis tools

## Architecture

```
Event Camera → SNN Model → Optical Flow → Flight Controller → Control Commands → Quadrotor
     ↓              ↓           ↓              ↓                    ↓
  Event Data → Flow Vectors → Angular Vel → PID Control → Motor Commands
```

## Components

### Core Components

1. **`flight_controller.py`** - Main flight controller implementation
   - `FlightController` - Primary control logic
   - `OpticalFlowProcessor` - Processes optical flow from SNN
   - `PIDController` - PID control for attitude and position
   - `ControlCommand` - Control command data structure
   - `QuadrotorState` - Quadrotor state representation

2. **`control_integration.py`** - Integration with neuromorphic vision system
   - `ControlIntegration` - Main integration class
   - `SafetyMonitor` - Safety monitoring and emergency procedures
   - `ControlSignalRecorder` - Recording and analysis tools

3. **`control_signal_recorder.py`** - Data recording and analysis
   - `ControlSignalRecorder` - Records control signals and states
   - `ControlRecord` - Single control record data structure
   - Analysis and visualization tools

### Scripts

4. **`scripts/run_realtime_control.py`** - Real-time control demonstration
5. **`examples/vision_to_control_demo.py`** - Complete pipeline demonstration

## Quick Start

### Basic Usage

```python
from control.flight_controller import FlightController, ControlMode
from control.control_integration import ControlIntegration, ControlConfig

# Create flight controller
controller = FlightController(
    sensor_size=(180, 240),
    focal_length=208.0
)

# Set control mode
controller.set_control_mode(ControlMode.HOVER)

# Process optical flow and generate control command
flow_vectors = torch.randn(1, 8, 1, 1)  # From SNN model
control_cmd = controller.process_optical_flow(flow_vectors)

print(f"Thrust: {control_cmd.thrust}")
print(f"Roll rate: {control_cmd.roll_rate}")
print(f"Pitch rate: {control_cmd.pitch_rate}")
print(f"Yaw rate: {control_cmd.yaw_rate}")
```

### Real-time Control

```python
from control.control_integration import ControlIntegration, ControlConfig

# Create control configuration
config = ControlConfig(
    model_path="models/trained_model.pth",
    model_type="SpikingRec4ptNet",
    device="cuda",
    control_frequency=30.0,
    vision_frequency=30.0
)

# Create control integration
control_integration = ControlIntegration(config)

# Set up callbacks
def control_callback(command):
    print(f"Control: {command.mode.value} - T:{command.thrust:.3f}")

control_integration.set_control_callback(control_callback)

# Start control system
control_integration.start()

# Process vision data
event_data = {"net_input": torch.randn(1, 2, 180, 240)}
control_integration.process_vision_data(event_data)

# Stop control system
control_integration.stop()
```

### Running the Demo

```bash
# Run hover demo
python examples/vision_to_control_demo.py --mode hover --duration 30

# Run translation demo
python examples/vision_to_control_demo.py --mode translation --target 1 0 1.5

# Run with visualization
python examples/vision_to_control_demo.py --mode hover --visualize

# Run real-time control
python scripts/run_realtime_control.py --simulate --duration 30
```

## Control Modes

### 1. Hover Mode
Maintains stable hover position using optical flow feedback.

```python
controller.set_control_mode(ControlMode.HOVER)
```

### 2. Translation Mode
Moves to a target position using position control.

```python
target_position = np.array([1.0, 0.0, 1.5])  # [x, y, z] in meters
controller.set_desired_position(target_position)
controller.set_control_mode(ControlMode.TRANSLATION)
```

### 3. Rotation Mode
Rotates to a target yaw angle.

```python
target_yaw = math.pi / 2  # 90 degrees
controller.set_desired_yaw(target_yaw)
controller.set_control_mode(ControlMode.ROTATION)
```

### 4. Combined Mode
Combines translation and rotation control.

```python
controller.set_control_mode(ControlMode.COMBINED)
```

## Configuration

### Control Parameters

```yaml
# configs/realtime_control.yml
control:
  frequency: 30.0  # Hz
  max_velocity: 2.0  # m/s
  max_angular_velocity: 1.0  # rad/s
  max_thrust: 1.0  # normalized [0, 1]
  min_thrust: 0.1  # normalized [0, 1]

sensor:
  size: [180, 240]  # [height, width]
  focal_length: 208.0  # pixels

safety:
  max_altitude: 5.0  # meters
  min_altitude: 0.1  # meters
  emergency_landing_threshold: 0.1  # meters
```

### PID Controller Tuning

```python
# Adjust PID gains for different control axes
controller.roll_controller.kp = 2.0
controller.roll_controller.ki = 0.1
controller.roll_controller.kd = 0.5

controller.pitch_controller.kp = 2.0
controller.pitch_controller.ki = 0.1
controller.pitch_controller.kd = 0.5

controller.yaw_controller.kp = 1.0
controller.yaw_controller.ki = 0.0
controller.yaw_controller.kd = 0.2
```

## Safety Features

### Emergency Procedures

```python
# Emergency landing
controller.emergency_land()

# Check if landed
if controller.is_landed():
    print("Quadrotor has landed")

# Emergency stop
control_integration.emergency_stop_control()
```

### Safety Monitoring

```python
# Check safety status
safety_status = control_integration.safety_monitor.get_status()
print(f"Safety violations: {safety_status['violations']}")

# Monitor performance
performance_stats = control_integration.get_performance_stats()
print(f"Control frequency: {performance_stats['control_frequency']:.2f} Hz")
```

## Data Recording and Analysis

### Recording Control Signals

```python
from control.control_signal_recorder import ControlSignalRecorder

# Create recorder
recorder = ControlSignalRecorder(max_records=1000)

# Start recording
recorder.start_recording()

# Record control commands
recorder.record_control_command(command, state)

# Stop recording
recorder.stop_recording()

# Save records
recorder.save_records("control_records.json")
```

### Analysis and Visualization

```python
# Get statistics
stats = recorder.get_statistics()
print(f"Total records: {stats['total_records']}")
print(f"Duration: {stats['duration']:.2f} seconds")
print(f"Frequency: {stats['frequency']:.2f} Hz")

# Plot control signals
recorder.plot_control_signals("control_plot.png", show=True)

# Get data as DataFrame
df = recorder.get_records_dataframe()
print(df.head())
```

## Hardware Support

### CPU Implementation
```python
config = ControlConfig(device="cpu")
```

### GPU Implementation
```python
config = ControlConfig(device="cuda")
```

### Jetson Nano
```python
config = ControlConfig(
    device="cuda",
    control_frequency=20.0,  # Lower frequency for embedded
    vision_frequency=20.0
)
```

### Intel Loihi
```python
config = ControlConfig(
    model_type="LoihiRec4ptNet",
    device="loihi"
)
```

## Performance Optimization

### Control Frequency Tuning
- **High performance**: 60 Hz
- **Balanced**: 30 Hz (default)
- **Low power**: 20 Hz
- **Embedded**: 10-15 Hz

### Memory Optimization
```python
# Reduce buffer sizes for memory-constrained systems
recorder = ControlSignalRecorder(max_records=100)  # Instead of 1000
```

### Real-time Optimization
```python
# Use lower precision for faster computation
config = ControlConfig(
    control_frequency=30.0,
    vision_frequency=30.0
)
```

## Troubleshooting

### Common Issues

1. **High control latency**
   - Reduce control frequency
   - Optimize model inference
   - Check system resources

2. **Unstable control**
   - Tune PID gains
   - Check optical flow quality
   - Verify sensor calibration

3. **Memory issues**
   - Reduce buffer sizes
   - Use CPU instead of GPU
   - Clear old records

4. **Safety violations**
   - Check altitude limits
   - Verify velocity constraints
   - Review control limits

### Debug Mode

```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Enable performance profiling
config = ControlConfig(
    debug=True,
    profiling=True
)
```

## API Reference

### FlightController

```python
class FlightController:
    def __init__(self, sensor_size, focal_length, control_limits)
    def set_control_mode(self, mode: ControlMode)
    def set_desired_position(self, position: np.ndarray)
    def set_desired_velocity(self, velocity: np.ndarray)
    def set_desired_yaw(self, yaw: float)
    def process_optical_flow(self, flow_vectors: torch.Tensor) -> ControlCommand
    def emergency_land(self)
    def is_landed(self) -> bool
    def reset_controllers(self)
```

### ControlIntegration

```python
class ControlIntegration:
    def __init__(self, config: ControlConfig)
    def start(self)
    def stop(self)
    def process_vision_data(self, event_data: dict)
    def update_quadrotor_state(self, state: QuadrotorState)
    def set_control_callback(self, callback: Callable)
    def set_state_callback(self, callback: Callable)
    def set_error_callback(self, callback: Callable)
    def get_performance_stats(self) -> dict
    def emergency_stop_control(self)
```

### ControlSignalRecorder

```python
class ControlSignalRecorder:
    def __init__(self, max_records: int = 10000)
    def start_recording(self)
    def stop_recording(self)
    def record_control_command(self, command: ControlCommand, state: QuadrotorState)
    def get_records(self, last_n: Optional[int] = None) -> List[ControlRecord]
    def get_records_dataframe(self, last_n: Optional[int] = None) -> pd.DataFrame
    def save_records(self, filename: str, format: str = "auto")
    def load_records(self, filename: str, format: str = "auto")
    def get_statistics(self) -> dict
    def plot_control_signals(self, filename: Optional[str] = None, show: bool = True)
```

## Examples

See the `examples/` directory for complete examples:

- `vision_to_control_demo.py` - Complete pipeline demonstration
- `hover_demo.py` - Hover control example
- `translation_demo.py` - Translation control example
- `rotation_demo.py` - Rotation control example

## Contributing

When contributing to the control system:

1. Follow the existing code structure and naming conventions
2. Add comprehensive tests for new functionality
3. Update documentation for new features
4. Ensure safety features are properly implemented
5. Test on different hardware platforms

## License

This control system is part of the neuromorphic vision-to-control pipeline project. See the main project LICENSE for details.

## References

1. "Fully neuromorphic vision and control for autonomous drone flight" - Science Robotics (2023)
2. "Event-based Vision: A Survey" - IEEE Transactions on Pattern Analysis and Machine Intelligence (2020)
3. "Spiking Neural Networks for Event-based Vision" - Frontiers in Neuroscience (2021)
