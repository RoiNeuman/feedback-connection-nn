# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a neural network project with feedback connections built in Python using PyTorch Lightning. The project provides a command-line interface for training neural network models with different feedback connection configurations and comparing their performance.

## Development Commands

### Package Management
- Install dependencies: `uv sync`
- Install with dev dependencies: `uv sync --group dev`

### Code Quality
- Format code: `uv run black .`
- Sort imports: `uv run isort .`
- Lint code: `uv run flake8`
- Type checking: `uv run mypy fc_nn/`

### Testing
- Run tests: `uv run pytest`

### CLI Usage
The package installs a `fc-nn` command with the following subcommands:
- `fc-nn train-small-heart-model` - Train with small architecture ([13,13,6,6] hidden layers)
- `fc-nn train-large-heart-model` - Train with large architecture ([26,26,13,13,6] hidden layers)
- `fc-nn evaluate` - Evaluate the model (placeholder)
- `fc-nn infer` - Run inference on the model (placeholder)
- `fc-nn test` - Test the model (prints random tensor)

## Architecture Overview

The project follows a modular, declarative architecture with clean separation of concerns:

### Core Architecture Pattern
The system uses a **declarative experiment configuration** pattern where each experiment is defined by properties rather than imperative code:

1. **ExperimentConfig (Abstract Base)** - Defines the interface via properties:
   - `dataset_loader` - Function to load the dataset
   - `model_class` - PyTorch Lightning model class to use
   - `hidden_sizes` - List of hidden layer sizes
   - `trainer_class` - Trainer implementation class

2. **ExperimentRunner (Generic)** - Orchestrates experiments using any config
3. **Specific Configurations** - Implement the abstract properties for different experiments

### Directory Structure & Responsibilities

- **`core/`** - Generic, reusable abstractions
  - `experiment_config.py` - Abstract base class with declarative properties
  - `experiment.py` - Generic experiment runner that works with any config
  - `base_trainer.py` - Abstract trainer interface

- **`experiment_configs/`** - Dataset/model-specific configurations
  - `heart_experiment_config.py` - Small architecture config
  - `large_heart_experiment_config.py` - Large architecture config
  - Each config declares its dataset loader, model class, architecture, and trainer class

- **`trainers/`** - Training implementations
  - `direct_feedback_trainer.py` - Generic trainer that accepts any model class

- **`models/`** - PyTorch Lightning model implementations
  - `direct_feedback_connections_model.py` - Feedback neural network model

- **`data_preprocess/`** - Dataset loading and preprocessing
  - `heart_dataset.py` / `heart_disease_dataset.py` - Heart disease dataset loaders

### Key Design Principles

1. **Declarative Configuration**: Experiments are defined by properties, not imperative code
2. **Generic Core**: Core classes work with any dataset/model through interfaces
3. **Modular Trainers**: Trainers accept model classes rather than hardcoding them
4. **Type Safety**: Full type annotations with mypy compatibility

### Adding New Experiments

To add a new experiment configuration:

1. Create a new class in `experiment_configs/` inheriting from `ExperimentConfig`
2. Implement the 4 required properties:
   - `dataset_loader` - Return your dataset loading function
   - `model_class` - Return your PyTorch Lightning model class  
   - `hidden_sizes` - Return list of hidden layer sizes
   - `trainer_class` - Return your trainer class (usually `DirectFeedbackTrainer`)
3. Add a CLI command that instantiates your config and passes it to `ExperimentRunner`

### Key Dependencies
- **torch/torchvision** - PyTorch for neural network functionality
- **lightning** - PyTorch Lightning for training infrastructure
- **click** - Command-line interface framework
- **scikit-learn** - Model evaluation metrics
- **matplotlib/seaborn** - Visualization
- **huggingface-hub** - Dataset loading

### Development Dependencies
- **black** - Code formatting (line-length 100, skip string normalization)
- **isort** - Import sorting (black profile)
- **flake8** with flake8-bugbear - Linting (max-line-length 100)
- **mypy** - Type checking
- **pytest** - Testing framework

## Development Notes

- The project uses Python 3.13+ as the minimum version
- Code follows black formatting with 100 character line length
- All code is fully type annotated for mypy compatibility
- The trainer instantiation is handled generically by the base ExperimentConfig class
- Model summary display is configurable via the `enable_model_summary` parameter