from typing import Callable

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectFeedbackNN(L.LightningModule):

    def __init__(
        self,
        input_size: int,
        hidden_sizes: list[int],
        output_size: int,
        learning_rate: float = 1e-3,
        forward_cycles: int = 2,
        max_epochs: int = 1000,
        loss_fn: Callable = F.binary_cross_entropy_with_logits,
    ):
        super(DirectFeedbackNN, self).__init__()

        self.learning_rate = learning_rate
        self.forward_cycles = max(forward_cycles, 1)
        self.max_epochs = max_epochs
        self.loss_fn = loss_fn

        self.layers_m = nn.ParameterList()
        self.layers_b = nn.ParameterList()
        self.layers_f = nn.ParameterList()

        for layer in range(len(hidden_sizes) + 1):
            if layer == 0:
                # Xavier/Glorot initialization for better gradient flow
                weight = torch.randn(input_size, hidden_sizes[layer]) * torch.sqrt(
                    torch.tensor(2.0 / (input_size + hidden_sizes[layer]))
                )
                self.layers_m.append(nn.Parameter(weight, requires_grad=True))
            elif layer == len(hidden_sizes):
                weight = torch.randn(hidden_sizes[layer - 1], output_size) * torch.sqrt(
                    torch.tensor(2.0 / (hidden_sizes[layer - 1] + output_size))
                )
                self.layers_m.append(nn.Parameter(weight, requires_grad=True))
            else:
                weight = torch.randn(hidden_sizes[layer - 1], hidden_sizes[layer]) * torch.sqrt(
                    torch.tensor(2.0 / (hidden_sizes[layer - 1] + hidden_sizes[layer]))
                )
                self.layers_m.append(nn.Parameter(weight, requires_grad=True))

        for layer in range(len(hidden_sizes) + 1):
            if layer == len(hidden_sizes):
                self.layers_b.append(nn.Parameter(torch.zeros(output_size), requires_grad=True))
            else:
                self.layers_b.append(
                    nn.Parameter(torch.zeros(hidden_sizes[layer]), requires_grad=True)
                )

        if self.forward_cycles > 1:
            for layer in range(len(hidden_sizes)):
                if layer == len(hidden_sizes) - 1:
                    # Feedback from output layer to last hidden layer - smaller initialization
                    weight = (
                        torch.randn(output_size, hidden_sizes[layer]) * 0.01
                    )  # Much smaller weights for feedback
                    self.layers_f.append(nn.Parameter(weight, requires_grad=True))
                else:
                    # Feedback from next hidden layer to current - smaller init
                    weight = (
                        torch.randn(hidden_sizes[layer + 1], hidden_sizes[layer]) * 0.01
                    )  # Much smaller weights for feedback
                    self.layers_f.append(nn.Parameter(weight, requires_grad=True))

    def forward(self, input):
        layers_h = []
        h = F.relu((input @ self.layers_m[0]) + self.layers_b[0])
        layers_h.append(h)
        for layer in range(1, len(self.layers_m)):
            if layer == len(self.layers_m) - 1:
                # Output layer: no activation (raw logits)
                h = (layers_h[layer - 1] @ self.layers_m[layer]) + self.layers_b[layer]
            else:
                # Hidden layers: ReLU activation
                h = F.relu((layers_h[layer - 1] @ self.layers_m[layer]) + self.layers_b[layer])
            layers_h.append(h)
        if self.forward_cycles > 1:
            for _ in range(1, self.forward_cycles):
                for layer in range(len(self.layers_m)):
                    if layer == 0:
                        # First hidden layer: input + feedback from next layer
                        layers_h[layer] = F.relu(
                            (input @ self.layers_m[layer])
                            + (layers_h[layer + 1] @ self.layers_f[layer])
                            + self.layers_b[layer]
                        )
                    elif layer == len(self.layers_m) - 1:
                        # Output layer: only forward from previous (no feedback, no activation)
                        layers_h[layer] = (
                            layers_h[layer - 1] @ self.layers_m[layer]
                        ) + self.layers_b[layer]
                    else:
                        # Middle hidden layers: forward from previous + feedback from next
                        layers_h[layer] = F.relu(
                            (layers_h[layer - 1] @ self.layers_m[layer])
                            + (layers_h[layer + 1] @ self.layers_f[layer])
                            + self.layers_b[layer]
                        )
        # Return logits (no sigmoid) since we're using binary_cross_entropy_with_logits
        return layers_h[-1]

    def configure_optimizers(self):
        # Ensure learning rate is not None, use default if needed
        lr = self.learning_rate if self.learning_rate is not None else 1e-3
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        return optimizer

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        outputs = self.forward(inputs)
        loss = self.loss_fn(outputs, targets)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, targets = batch
        outputs = self.forward(inputs)
        loss = self.loss_fn(outputs, targets)
        self.log("val_loss", loss)
        return loss

    def test_step(self, batch, batch_idx):
        inputs, targets = batch
        outputs = self.forward(inputs)
        loss = self.loss_fn(outputs, targets)
        self.log("test_loss", loss)
        return loss
