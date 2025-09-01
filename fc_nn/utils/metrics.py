import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def calculate_metrics(test_labels, test_pred_binary):
    """Calculate evaluation metrics for binary classification."""
    test_labels_np = test_labels.numpy().flatten()
    test_pred_np = test_pred_binary.numpy().flatten()

    accuracy = accuracy_score(test_labels_np, test_pred_np)
    precision = precision_score(test_labels_np, test_pred_np, zero_division=0)
    recall = recall_score(test_labels_np, test_pred_np, zero_division=0)
    f1 = f1_score(test_labels_np, test_pred_np, zero_division=0)

    return accuracy, precision, recall, f1


def predictions_from_logits(logits, threshold=0.5):
    """Convert logits to binary predictions."""
    probabilities = torch.sigmoid(logits)
    return (probabilities > threshold).float()
