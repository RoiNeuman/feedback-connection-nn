import torch

from fc_nn.utils.metrics import calculate_metrics, predictions_from_logits


class ModelEvaluator:
    """Handles model evaluation and metrics calculation."""

    def __init__(self, model, test_inputs, test_labels):
        self.model = model
        self.test_inputs = test_inputs
        self.test_labels = test_labels

    def evaluate(self):
        """Evaluate the model and return metrics."""
        self.model.eval()
        with torch.no_grad():
            test_logits = self.model(self.test_inputs)
            test_pred_binary = predictions_from_logits(test_logits)

        accuracy, precision, recall, f1 = calculate_metrics(self.test_labels, test_pred_binary)

        return accuracy, precision, recall, f1
