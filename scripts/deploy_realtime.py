#!/usr/bin/env python3
"""
Real-time Deployment Script for Neuromorphic Vision-to-Control Pipeline

This script provides real-time inference capabilities for the trained SNN model,
optimized for both CPU and GPU deployment scenarios.
"""

import os
import sys
import time
import argparse
import threading
import queue
from pathlib import Path
from collections import deque
import numpy as np
import torch
import cv2
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import mlflow
from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from models.model import *
from utils.utils import load_model
from utils.homography import HomographyWarping
from utils.visualization import Visualization


class RealTimeInference:
    """Real-time inference engine for SNN optical flow estimation."""
    
    def __init__(self, run_id, config_path="configs/eval_flow.yml", target_fps=30):
        self.run_id = run_id
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps
        
        # Load model and configuration
        self.config_parser = YAMLParser(config_path)
        self.config = self._load_model_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"🚀 Initializing Real-time Inference Engine")
        print(f"   Device: {self.device}")
        print(f"   Target FPS: {target_fps}")
        print(f"   Frame time: {self.frame_time:.3f}s")
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Initialize components
        self.homography = None
        self.visualization = None
        self._setup_components()
        
        # Performance tracking
        self.performance_stats = {
            'frame_count': 0,
            'total_time': 0.0,
            'inference_times': deque(maxlen=100),
            'fps_history': deque(maxlen=100),
            'spike_rates': deque(maxlen=100)
        }
        
        # State management
        self.model_states = None
        self.is_running = False
        
    def _load_model_config(self):
        """Load model configuration from MLflow."""
        try:
            run = mlflow.get_run(self.run_id)
            config = self.config_parser.merge_configs(run.data.params)
            config = self.config_parser.combine_entries(config)
            
            # Override for real-time deployment
            config["loader"]["batch_size"] = 1
            config["vis"]["enabled"] = False
            config["vis"]["store"] = False
            config["vis"]["bars"] = False
            
            print(f"✓ Loaded configuration for run: {self.run_id}")
            return config
        except Exception as e:
            print(f"❌ Failed to load model configuration: {e}")
            sys.exit(1)
    
    def _load_model(self):
        """Load the trained model."""
        try:
            num_bins = 2 if self.config["data"]["voxel"] is None else self.config["data"]["voxel"]
            model = eval(self.config["model"]["name"])(
                self.config["model"].copy(), 
                self.config["data"]["crop"], 
                num_bins
            )
            model = model.to(self.device)
            model = load_model(self.run_id, model, self.device)
            print(f"✓ Loaded model: {self.config['model']['name']}")
            return model
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            sys.exit(1)
    
    def _setup_components(self):
        """Setup homography and visualization components."""
        try:
            # Initialize homography for flow projection
            self.homography = HomographyWarping(
                self.config, 
                flow_scaling=self.config["loss"]["flow_scaling"]
            )
            
            # Initialize visualization if enabled
            if self.config.get("vis", {}).get("enabled", False):
                self.visualization = Visualization(self.config)
            
            print("✓ Components initialized")
        except Exception as e:
            print(f"⚠️  Component setup warning: {e}")
    
    def preprocess_events(self, events_data):
        """Preprocess event data for real-time inference."""
        try:
            # Convert events to tensor format
            if isinstance(events_data, dict):
                # Handle different event formats
                if 'net_input' in events_data:
                    return events_data['net_input'].to(self.device)
                else:
                    # Convert raw events to tensor
                    return self._events_to_tensor(events_data)
            elif isinstance(events_data, torch.Tensor):
                return events_data.to(self.device)
            else:
                raise ValueError("Unsupported event data format")
        except Exception as e:
            print(f"❌ Event preprocessing error: {e}")
            return None
    
    def _events_to_tensor(self, events):
        """Convert raw event data to model input tensor."""
        # This is a simplified version - in practice, you'd use the full encoding pipeline
        if 'x' in events and 'y' in events and 't' in events and 'p' in events:
            # Create event count representation
            sensor_size = self.config["loader"]["resolution"]
            event_tensor = torch.zeros(2, sensor_size[0], sensor_size[1])
            
            # Fill positive and negative event channels
            pos_mask = events['p'] > 0
            neg_mask = events['p'] < 0
            
            for i in range(len(events['x'])):
                x, y = int(events['x'][i]), int(events['y'][i])
                if 0 <= x < sensor_size[1] and 0 <= y < sensor_size[0]:
                    if pos_mask[i]:
                        event_tensor[0, y, x] += 1
                    else:
                        event_tensor[1, y, x] += 1
            
            return event_tensor.unsqueeze(0)  # Add batch dimension
        else:
            # Return empty tensor if no events
            sensor_size = self.config["loader"]["resolution"]
            return torch.zeros(1, 2, sensor_size[0], sensor_size[1])
    
    def inference_step(self, events_data):
        """Single inference step with performance tracking."""
        start_time = time.time()
        
        try:
            # Preprocess events
            input_tensor = self.preprocess_events(events_data)
            if input_tensor is None:
                return None
            
            # Forward pass
            with torch.no_grad():
                output = self.model(input_tensor)
            
            # Calculate spike rate if available
            if 'spikes' in output:
                spike_rate = output['spikes'].mean().item()
                self.performance_stats['spike_rates'].append(spike_rate)
            
            # Track performance
            inference_time = time.time() - start_time
            self.performance_stats['inference_times'].append(inference_time)
            self.performance_stats['frame_count'] += 1
            self.performance_stats['total_time'] += inference_time
            
            # Calculate current FPS
            if len(self.performance_stats['inference_times']) > 1:
                current_fps = 1.0 / np.mean(list(self.performance_stats['inference_times'])[-10:])
                self.performance_stats['fps_history'].append(current_fps)
            
            return output
            
        except Exception as e:
            print(f"❌ Inference error: {e}")
            return None
    
    def process_flow_output(self, model_output):
        """Process model output to extract optical flow."""
        try:
            if 'flow_vectors' not in model_output:
                return None
            
            # Scale flow vectors
            flow_vectors = model_output['flow_vectors'] * self.config["loss"]["flow_scaling"]
            
            # Project to flow map using homography
            if self.homography is not None:
                flow_map = self.homography.get_flow_map(flow_vectors)
                return flow_map[-1] if isinstance(flow_map, list) else flow_map
            else:
                return flow_vectors
            
        except Exception as e:
            print(f"❌ Flow processing error: {e}")
            return None
    
    def get_performance_stats(self):
        """Get current performance statistics."""
        if self.performance_stats['frame_count'] == 0:
            return {}
        
        avg_inference_time = np.mean(self.performance_stats['inference_times'])
        current_fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0
        avg_spike_rate = np.mean(self.performance_stats['spike_rates']) if self.performance_stats['spike_rates'] else 0
        
        return {
            'frame_count': self.performance_stats['frame_count'],
            'avg_inference_time': avg_inference_time,
            'current_fps': current_fps,
            'target_fps': self.target_fps,
            'fps_efficiency': (current_fps / self.target_fps) * 100,
            'avg_spike_rate': avg_spike_rate,
            'total_time': self.performance_stats['total_time']
        }
    
    def reset_model_states(self):
        """Reset model states for new sequence."""
        if hasattr(self.model, 'reset_states'):
            self.model.reset_states()
        print("✓ Model states reset")
    
    def run_realtime_loop(self, event_source, duration=None, visualize=False):
        """Run real-time inference loop."""
        print(f"\n🚀 Starting real-time inference loop")
        print(f"   Duration: {'Infinite' if duration is None else f'{duration}s'}")
        print(f"   Visualization: {visualize}")
        print(f"   Press Ctrl+C to stop")
        
        self.is_running = True
        start_time = time.time()
        last_stats_time = time.time()
        
        try:
            while self.is_running:
                loop_start = time.time()
                
                # Get events from source
                events = event_source.get_events()
                if events is None:
                    time.sleep(0.001)  # Small delay if no events
                    continue
                
                # Run inference
                output = self.inference_step(events)
                if output is None:
                    continue
                
                # Process flow output
                flow_map = self.process_flow_output(output)
                
                # Visualization
                if visualize and flow_map is not None:
                    self._visualize_output(flow_map, output)
                
                # Print periodic stats
                current_time = time.time()
                if current_time - last_stats_time >= 5.0:  # Every 5 seconds
                    stats = self.get_performance_stats()
                    self._print_stats(stats)
                    last_stats_time = current_time
                
                # Check duration limit
                if duration is not None and (current_time - start_time) >= duration:
                    print(f"\n⏰ Duration limit reached ({duration}s)")
                    break
                
                # Frame rate control
                elapsed = time.time() - loop_start
                sleep_time = max(0, self.frame_time - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            print(f"\n⏹️  Stopping real-time loop...")
        finally:
            self.is_running = False
            self._print_final_stats()
    
    def _visualize_output(self, flow_map, model_output):
        """Visualize model output."""
        try:
            if self.visualization is not None:
                # Convert flow map to visualization format
                flow_vis = flow_map.cpu().numpy() if torch.is_tensor(flow_map) else flow_map
                
                # Create visualization
                cv2.imshow('Optical Flow', flow_vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.is_running = False
        except Exception as e:
            print(f"⚠️  Visualization error: {e}")
    
    def _print_stats(self, stats):
        """Print performance statistics."""
        print(f"\n📊 Performance Stats:")
        print(f"   Frames: {stats['frame_count']}")
        print(f"   FPS: {stats['current_fps']:.1f} (target: {stats['target_fps']})")
        print(f"   Efficiency: {stats['fps_efficiency']:.1f}%")
        print(f"   Inference time: {stats['avg_inference_time']*1000:.1f}ms")
        print(f"   Spike rate: {stats['avg_spike_rate']:.4f}")
    
    def _print_final_stats(self):
        """Print final performance statistics."""
        stats = self.get_performance_stats()
        print(f"\n🏁 Final Performance Summary:")
        print(f"   Total frames: {stats['frame_count']}")
        print(f"   Average FPS: {stats['current_fps']:.2f}")
        print(f"   Total time: {stats['total_time']:.2f}s")
        print(f"   Average inference time: {stats['avg_inference_time']*1000:.1f}ms")
        print(f"   Average spike rate: {stats['avg_spike_rate']:.4f}")


class EventSource:
    """Base class for event data sources."""
    
    def get_events(self):
        """Get next batch of events. Override in subclasses."""
        return None


class H5EventSource(EventSource):
    """Event source from H5 files."""
    
    def __init__(self, data_path, config):
        self.data_loader = H5Loader(config)
        self.dataloader = torch.utils.data.DataLoader(
            self.data_loader,
            batch_size=1,
            collate_fn=self.data_loader.custom_collate
        )
        self.iterator = iter(self.dataloader)
    
    def get_events(self):
        """Get events from H5 data loader."""
        try:
            return next(self.iterator)
        except StopIteration:
            return None


class SimulatedEventSource(EventSource):
    """Simulated event source for testing."""
    
    def __init__(self, sensor_size=(180, 180), event_rate=1000):
        self.sensor_size = sensor_size
        self.event_rate = event_rate
        self.time = 0.0
    
    def get_events(self):
        """Generate simulated events."""
        # Generate random events
        num_events = np.random.poisson(self.event_rate * 0.01)  # 10ms window
        
        events = {
            'x': np.random.randint(0, self.sensor_size[1], num_events),
            'y': np.random.randint(0, self.sensor_size[0], num_events),
            't': np.full(num_events, self.time),
            'p': np.random.choice([-1, 1], num_events)
        }
        
        self.time += 0.01  # 10ms timestep
        return events


def main():
    """Main function for real-time deployment."""
    parser = argparse.ArgumentParser(
        description="Deploy trained SNN model for real-time inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with H5 data
  python scripts/deploy_realtime.py 8d25af651dd64808beecc285dd1b5c69 --source h5 --data-path data/sr_dataset_gt/sr_dataset_test
  
  # Run with simulated data
  python scripts/deploy_realtime.py 8d25af651dd64808beecc285dd1b5c69 --source simulated
  
  # Run for 30 seconds with visualization
  python scripts/deploy_realtime.py 8d25af651dd64808beecc285dd1b5c69 --source simulated --duration 30 --visualize
        """
    )
    
    parser.add_argument("run_id", help="MLflow run ID of the trained model")
    parser.add_argument(
        "--source",
        choices=["h5", "simulated"],
        default="simulated",
        help="Event data source"
    )
    parser.add_argument(
        "--data-path",
        default="data/sr_dataset_gt/sr_dataset_test",
        help="Path to H5 data (for h5 source)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target FPS for real-time processing"
    )
    parser.add_argument(
        "--duration",
        type=int,
        help="Duration to run in seconds (infinite if not specified)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Enable visualization"
    )
    parser.add_argument(
        "--config",
        default="configs/eval_flow.yml",
        help="Configuration file"
    )
    
    args = parser.parse_args()
    
    # Create inference engine
    engine = RealTimeInference(
        run_id=args.run_id,
        config_path=args.config,
        target_fps=args.fps
    )
    
    # Create event source
    if args.source == "h5":
        # Update config for H5 source
        config = engine.config.copy()
        config["data"]["path"] = args.data_path
        event_source = H5EventSource(args.data_path, config)
    else:
        event_source = SimulatedEventSource()
    
    # Run real-time loop
    engine.run_realtime_loop(
        event_source=event_source,
        duration=args.duration,
        visualize=args.visualize
    )


if __name__ == "__main__":
    main()

