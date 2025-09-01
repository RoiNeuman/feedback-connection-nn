# Feedback Connection Neural Networks

A modular neural network research project implementing feedback connections using PyTorch Lightning. The project provides a declarative configuration system for comparing different model architectures and training approaches.

## Features

- **Feedback Neural Networks**: Implements DirectFeedbackNN with configurable forward cycles
- **Modular Architecture**: Declarative experiment configuration system
- **Multiple Datasets**: Currently supports heart disease prediction datasets
- **Architecture Comparison**: Compare different network sizes and feedback configurations
- **CLI Interface**: Easy-to-use command line interface for running experiments
- **Type Safe**: Full type annotations with mypy compatibility

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd feedback-connection-nn

# Install dependencies
uv sync --group dev
```

### Running Experiments

Train models with different architectures:

```bash
# Small architecture [13,13,6,6]
fc-nn train-small-heart-model

# Large architecture [26,26,13,13,6]
fc-nn train-large-heart-model
```

### Development

```bash
# Format code
uv run black .
uv run isort .

# Type checking and linting
uv run mypy fc_nn/
uv run flake8

# Run tests
uv run pytest
```

## Architecture

The project uses a **declarative experiment configuration** pattern:

```python
# Define experiments through properties, not imperative code
class MyExperimentConfig(ExperimentConfig):
    @property
    def dataset_loader(self) -> Callable:
        return my_dataset_loader
    
    @property 
    def model_class(self) -> Type[L.LightningModule]:
        return MyModelClass
    
    @property
    def hidden_sizes(self) -> list[int]:
        return [64, 32, 16]
    
    @property
    def trainer_class(self) -> Type[BaseTrainer]:
        return MyTrainer
```

### Key Components

- **`core/`** - Generic abstractions (ExperimentConfig, ExperimentRunner, BaseTrainer)
- **`experiment_configs/`** - Specific experiment configurations
- **`trainers/`** - Training implementations 
- **`models/`** - PyTorch Lightning model implementations
- **`data_preprocess/`** - Dataset loading and preprocessing

## Adding New Experiments

1. Create a new configuration class in `experiment_configs/`:

```python
class NewExperimentConfig(ExperimentConfig):
    @property
    def dataset_loader(self) -> Callable:
        return load_my_dataset
    
    @property
    def model_class(self) -> Type[L.LightningModule]:
        return MyModel
    
    @property
    def hidden_sizes(self) -> list[int]:
        return [128, 64, 32]
    
    @property 
    def trainer_class(self) -> Type[BaseTrainer]:
        return DirectFeedbackTrainer
```

2. Add a CLI command in `cli.py`:

```python
@cli.command()
def train_my_model():
    """Train my custom model."""
    config = NewExperimentConfig()
    runner = ExperimentRunner(config, print_summary=True)
    runner.run_forward_cycles_comparison()
```

## Model Performance

The system compares models with different forward cycle configurations:

- **Forward Cycles = 1**: Standard feedforward neural network
- **Forward Cycles > 1**: Network with feedback connections

Results include accuracy, precision, recall, and F1-score metrics with optional visualization.

## Requirements

- Python 3.13+
- PyTorch 2.8+
- PyTorch Lightning 2.5+
- See `pyproject.toml` for complete dependency list

## Development

The project uses modern Python tooling:

- **uv** - Fast package management
- **black** - Code formatting (100 char lines)
- **isort** - Import sorting
- **flake8** - Linting with bugbear plugin
- **mypy** - Static type checking
- **pytest** - Testing framework

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]