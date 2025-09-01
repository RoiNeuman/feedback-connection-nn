from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional, Type

import lightning as L
import torch

from fc_nn.core.base_trainer import BaseTrainer


class ExperimentConfig(ABC):
    """Abstract base class for experiment configurations."""

    def __init__(self, enable_model_summary: bool = False):
        self._trainer_cache: Optional[BaseTrainer] = None
        self.enable_model_summary = enable_model_summary

    @property
    @abstractmethod
    def dataset_loader(self) -> Callable:
        """Get the dataset loading function.

        Returns:
            Function that loads the dataset and returns train/val/test splits.
        """
        pass

    @property
    @abstractmethod
    def model_class(self) -> Type[L.LightningModule]:
        """Get the model class to use for this experiment.

        Returns:
            Model class (not instance) to be used in the trainer.
        """
        pass

    @property
    @abstractmethod
    def hidden_sizes(self) -> list[int]:
        """Get the hidden layer sizes for this experiment.

        Returns:
            List of hidden layer sizes.
        """
        pass

    @property
    @abstractmethod
    def trainer_class(self) -> Type[BaseTrainer]:
        """Get the trainer class to use for this experiment.

        Returns:
            Trainer class (not instance) that implements BaseTrainer interface.
        """
        pass

    def load_data(self) -> Dict[str, torch.Tensor]:
        """Load and prepare the dataset using the dataset_loader property.

        Returns:
            Dictionary containing train/validation/test data as tensors.
            Expected keys:
            train_inputs, train_labels, val_inputs, val_labels, test_inputs, test_labels
        """
        train_inputs, train_labels, val_inputs, val_labels, test_inputs, test_labels = (
            self.dataset_loader()
        )

        # Convert to PyTorch tensors
        return {
            "train_inputs": torch.tensor(train_inputs, dtype=torch.float32),
            "train_labels": torch.tensor(train_labels, dtype=torch.float32),
            "val_inputs": torch.tensor(val_inputs, dtype=torch.float32),
            "val_labels": torch.tensor(val_labels, dtype=torch.float32),
            "test_inputs": torch.tensor(test_inputs, dtype=torch.float32),
            "test_labels": torch.tensor(test_labels, dtype=torch.float32),
        }

    def get_trainer(self) -> BaseTrainer:
        """Get the trainer instance for this experiment.

        Returns:
            Configured trainer instance that implements BaseTrainer interface.
        """
        if self._trainer_cache is None:
            # Load data to determine model dimensions
            data = self.load_data()
            input_size = data["train_inputs"].shape[1]
            output_size = data["train_labels"].shape[1] if data["train_labels"].ndim > 1 else 1

            self._trainer_cache = self.trainer_class(
                model_class=self.model_class,
                input_size=input_size,
                hidden_sizes=self.hidden_sizes,
                output_size=output_size,
                enable_model_summary=self.enable_model_summary,
            )
        return self._trainer_cache

    @abstractmethod
    def get_default_forward_cycles(self) -> list[int]:
        """Get default forward cycles values for comparison.

        Returns:
            List of forward cycle values to compare.
        """
        pass

    @abstractmethod
    def print_data_info(self, data: Dict[str, torch.Tensor]) -> None:
        """Print dataset-specific information.

        Args:
            data: The loaded dataset dictionary
        """
        pass
