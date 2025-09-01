import click
import torch

from fc_nn.core.experiment import ExperimentRunner
from fc_nn.experiment_configs.heart_experiment_config import HeartExperimentConfig
from fc_nn.experiment_configs.large_heart_experiment_config import (
    HeartDiseaseExperimentConfig,
)


@click.group()
def cli():
    """Feedback connections nn CLI"""
    pass


@cli.command()
def train_small_heart_model():
    """Train the model with two different forward_cycles values and compare results."""
    experiment_config = HeartExperimentConfig(
        enable_model_summary=True,
    )
    runner = ExperimentRunner(experiment_config, print_summary=True, plot_results=False)
    _ = runner.run_forward_cycles_comparison()


@cli.command()
def train_large_heart_model():
    """Train the model with larger architecture and compare results."""
    experiment_config = HeartDiseaseExperimentConfig(
        enable_model_summary=True,
    )
    runner = ExperimentRunner(experiment_config, print_summary=True, plot_results=False)
    _ = runner.run_forward_cycles_comparison()


@cli.command()
def evaluate():
    """Evaluate the model."""
    pass


@cli.command()
def infer():
    """Run inference on the model."""
    pass


@cli.command()
def test():
    """Test the model."""
    x = torch.rand(5, 3)
    print(x)
