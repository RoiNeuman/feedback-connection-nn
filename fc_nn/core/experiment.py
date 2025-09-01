import torch

from fc_nn.core.base_trainer import BaseTrainer
from fc_nn.core.experiment_config import ExperimentConfig
from fc_nn.utils.visualization import create_comparison_plot, print_comparison_summary


class ExperimentRunner:
    """Handles running experiments and comparing different model configurations."""

    def __init__(
        self,
        config: ExperimentConfig,
        print_summary: bool = False,
        plot_results: bool = False,
    ):
        self.config = config
        self.trainer: BaseTrainer | None = None
        self.data: dict[str, torch.Tensor] | None = None
        self.print_summary = print_summary
        self.plot_results = plot_results

    def load_data(self):
        """Load and prepare the dataset using the provided configuration."""
        self.data = self.config.load_data()
        self.trainer = self.config.get_trainer()

        self.config.print_data_info(self.data)
        return self.data

    def run_forward_cycles_comparison(self, forward_cycles_values: list[int] | None = None):
        """Run experiments comparing different forward_cycles values."""
        if self.data is None:
            self.load_data()

        if forward_cycles_values is None:
            forward_cycles_values = self.config.get_default_forward_cycles()

        results = {}

        assert self.trainer is not None  # Should be set by load_data
        assert self.data is not None  # Should be set by load_data

        for fc in forward_cycles_values:
            accuracy, precision, recall, f1 = self.trainer.train_model(fc, **self.data)
            results[fc] = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

        if self.print_summary:
            print_comparison_summary(results, forward_cycles_values)
        if self.plot_results:
            create_comparison_plot(results, forward_cycles_values)

        return results
