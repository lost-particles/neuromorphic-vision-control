#!/usr/bin/env python3
"""
Register the downloaded pre-trained model in MLflow

This script registers the downloaded model from vision_final.zip into the local
MLflow tracking system so it can be used with the existing evaluation pipeline.
"""

import os
import sys
import shutil
import mlflow
import mlflow.pytorch
from pathlib import Path
import json

def register_downloaded_model():
    """Register the downloaded model in MLflow."""
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri("mlruns")
    
    # Paths
    project_root = Path(__file__).parent
    downloaded_model_path = project_root / "data" / "vision_final" / "vision_final"
    mlflow_runs_path = project_root / "mlruns"
    
    # Create experiment if it doesn't exist
    experiment_name = "downloaded_models"
    try:
        experiment_id = mlflow.create_experiment(experiment_name)
        print(f"Created experiment: {experiment_name}")
    except mlflow.exceptions.MlflowException:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        experiment_id = experiment.experiment_id
        print(f"Using existing experiment: {experiment_name}")
    
    # Start MLflow run
    with mlflow.start_run(experiment_id=experiment_id, run_name="vision_final") as run:
        run_id = run.info.run_id
        print(f"Started MLflow run: {run_id}")
        
        # Load model parameters
        params_file = downloaded_model_path / "params" / "model"
        if params_file.exists():
            with open(params_file, 'r') as f:
                model_params = eval(f.read())
            
            # Log parameters
            for key, value in model_params.items():
                mlflow.log_param(key, value)
            print("Logged model parameters")
        
        # Load other parameters
        param_files = [
            "data", "distortion", "experiment", "loader", "loss", 
            "optimizer", "prev_runid", "spiking_neuron", "vis"
        ]
        
        for param_file in param_files:
            param_path = downloaded_model_path / "params" / param_file
            if param_path.exists():
                with open(param_path, 'r') as f:
                    value = f.read().strip()
                    mlflow.log_param(param_file, value)
        
        # Load metrics
        metrics_file = downloaded_model_path / "metrics" / "loss"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                lines = f.readlines()
                if lines:
                    # Get the last (final) loss value
                    last_line = lines[-1].strip()
                    parts = last_line.split()
                    if len(parts) >= 2:
                        final_loss = float(parts[1])
                        mlflow.log_metric("final_loss", final_loss)
                        print(f"Logged final loss: {final_loss}")
        
        # Copy model artifacts to MLflow
        artifacts_src = downloaded_model_path / "artifacts"
        artifacts_dst = Path(mlflow_runs_path) / experiment_id / run_id / "artifacts"
        artifacts_dst.mkdir(parents=True, exist_ok=True)
        
        if artifacts_src.exists():
            # Copy the entire artifacts directory
            shutil.copytree(artifacts_src, artifacts_dst, dirs_exist_ok=True)
            print("Copied model artifacts to MLflow")
            
        # Log the model artifacts (without trying to log as PyTorch model)
        model_path = artifacts_dst / "model" / "data" / "model.pth"
        if model_path.exists():
            # Just log the model file as an artifact
            mlflow.log_artifact(str(model_path), "model")
            print("Logged model artifact")
        
        # Log additional metadata
        mlflow.set_tag("model_type", "SplitLoihiRec4ptNet")
        mlflow.set_tag("source", "downloaded")
        mlflow.set_tag("loihi_compatible", "true")
        mlflow.set_tag("training_epochs", "220")
        
        print(f"Successfully registered model with run_id: {run_id}")
        print(f"Model can now be used with: python eval_flow.py {run_id}")
        
        return run_id

if __name__ == "__main__":
    try:
        run_id = register_downloaded_model()
        print(f"\n✅ Model registration complete!")
        print(f"Run ID: {run_id}")
        print(f"You can now use: python eval_flow.py {run_id}")
    except Exception as e:
        print(f"❌ Error registering model: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
