from typing import Callable, Dict, Type

import torch

from fc_nn.core.experiment_config import ExperimentConfig
from fc_nn.data_preprocess.heart_disease_dataset import load_heart_disease_dataset
from fc_nn.models.direct_feedback_connections_model import DirectFeedbackNN
from fc_nn.trainers.direct_feedback_trainer import DirectFeedbackTrainer


class HeartDiseaseExperimentConfig(ExperimentConfig):
    """Experiment configuration for heart disease dataset."""

    @property
    def dataset_loader(self) -> Callable:
        """Get the heart dataset loading function."""
        return load_heart_disease_dataset

    @property
    def model_class(self) -> Type:
        """Get the DirectFeedbackNN model class."""
        return DirectFeedbackNN

    @property
    def hidden_sizes(self) -> list[int]:
        """Get the hidden layer sizes for large heart dataset architecture."""
        return [26, 26, 13, 13, 6]

    @property
    def trainer_class(self) -> Type:
        """Get the DirectFeedbackTrainer class."""
        return DirectFeedbackTrainer

    def get_default_forward_cycles(self) -> list[int]:
        """Get default forward cycles values for heart dataset experiments."""
        return [1, len(self.hidden_sizes) + 1]  # [1, 6] for large architecture

    def print_data_info(self, data: Dict[str, torch.Tensor]) -> None:
        """Print heart dataset-specific information."""
        input_size = data["train_inputs"].shape[1]
        output_size = data["train_labels"].shape[1] if data["train_labels"].ndim > 1 else 1

        print(f"Dataset loader: {self.dataset_loader.__name__}")
        print(f"Model class: {self.model_class.__name__}")
        print(f"Input size: {input_size}")
        print(f"Output size: {output_size}")
        print(f"Hidden sizes: {self.hidden_sizes}")

        train_dist = torch.bincount(data['train_labels'].flatten().long())
        print(f"Train labels distribution: {train_dist}")
        print(f"Train labels mean: {data['train_labels'].mean().item():.4f}")
        min_val = data['train_inputs'].min().item()
        max_val = data['train_inputs'].max().item()
        print(f"Input data range: [{min_val:.4f}, {max_val:.4f}]")
