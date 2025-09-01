from abc import ABC, abstractmethod
from typing import Tuple, Type

import lightning as L
import torch


class BaseTrainer(ABC):
    """Abstract base class for model trainers."""

    def __init__(
        self,
        model_class: Type[L.LightningModule],
        input_size: int,
        hidden_sizes: list[int],
        output_size: int,
        enable_model_summary: bool = False,
    ):
        self.model_class = model_class
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.enable_model_summary = enable_model_summary

    @abstractmethod
    def train_model(
        self,
        forward_cycles: int,
        train_inputs: torch.Tensor,
        train_labels: torch.Tensor,
        val_inputs: torch.Tensor,
        val_labels: torch.Tensor,
        test_inputs: torch.Tensor,
        test_labels: torch.Tensor,
    ) -> Tuple[float, float, float, float]:
        """Train a model with specified parameters and return evaluation metrics.

        Args:
            forward_cycles: Number of forward cycles for the model
            train_inputs: Training input data
            train_labels: Training labels
            val_inputs: Validation input data
            val_labels: Validation labels
            test_inputs: Test input data
            test_labels: Test labels

        Returns:
            Tuple of (accuracy, precision, recall, f1) metrics
        """
        pass
