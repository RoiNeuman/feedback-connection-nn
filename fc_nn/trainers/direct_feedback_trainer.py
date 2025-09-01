from typing import Tuple

import lightning as L
import torch
from lightning.pytorch.tuner import Tuner
from torch.utils.data import DataLoader, TensorDataset

from fc_nn.core.base_trainer import BaseTrainer
from fc_nn.core.evaluator import ModelEvaluator


class DirectFeedbackTrainer(BaseTrainer):
    """Handles model training with different configurations for any model class."""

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
        """Train a model with specified forward_cycles and return evaluation metrics."""
        print(f"\n{'='*60}")
        print(f"TRAINING MODEL WITH FORWARD_CYCLES = {forward_cycles}")
        print(f"{'='*60}")

        torch.manual_seed(42 + forward_cycles)

        num_workers = 0

        train_dataloader = self._create_dataloader(train_inputs, train_labels, num_workers=num_workers, shuffle=True)
        val_dataloader = self._create_dataloader(val_inputs, val_labels, num_workers=num_workers)
        test_dataloader = self._create_dataloader(test_inputs, test_labels, num_workers=num_workers)

        model = self.model_class(
            input_size=self.input_size,
            hidden_sizes=self.hidden_sizes,
            output_size=self.output_size,
            forward_cycles=forward_cycles,
            max_epochs=50,
        )

        self._print_model_info(model, test_inputs)

        trainer = self._create_trainer(model)
        tuner = Tuner(trainer)

        self._tune_learning_rate(tuner, model, train_dataloader, val_dataloader)

        trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
        trainer.test(model, dataloaders=test_dataloader, verbose=False)

        evaluator = ModelEvaluator(model, test_inputs, test_labels)
        return evaluator.evaluate()

    def _create_dataloader(
            self,
            inputs,
            labels,
            batch_size=16,
            num_workers=0,
            shuffle=False,
        ):
        """Create a DataLoader from input tensors."""
        dataset = TensorDataset(inputs, labels)
        return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=shuffle)

    def _print_model_info(self, model, test_inputs):
        """Print model information and sample outputs."""
        print(f"Model has feedback connections: {model.forward_cycles > 1}")
        print(
            f"Number of feedback layers: {len(model.layers_f) if hasattr(model, 'layers_f') else 0}"
        )

        with torch.no_grad():
            test_sample = test_inputs[:5]
            output_sample = model(test_sample)
            print(f"Sample logits: {output_sample.flatten()[:3].tolist()}")
            print(f"Sample logits mean: {output_sample.mean().item():.6f}")
            print(f"Sample logits std: {output_sample.std().item():.6f}")
            print(f"Sample probs: {torch.sigmoid(output_sample).flatten()[:3].tolist()}")

    def _create_trainer(self, model):
        """Create a Lightning trainer."""
        return L.Trainer(
            accelerator="auto",
            devices="auto",
            max_epochs=model.max_epochs,
            enable_progress_bar=True,
            enable_model_summary=self.enable_model_summary,
            logger=False,
            enable_checkpointing=False,
        )

    def _tune_learning_rate(self, tuner, model, train_dataloader, val_dataloader):
        """Find and set the optimal learning rate."""
        lr_find_results = tuner.lr_find(
            model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
            num_training=200,
            min_lr=1e-8,
            max_lr=1e-0,
        )
        new_lr = lr_find_results.suggestion()
        if new_lr is not None:
            model.learning_rate = new_lr
