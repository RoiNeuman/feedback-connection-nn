import matplotlib.pyplot as plt
import seaborn as sns


def create_comparison_plot(results, forward_cycles_values):
    """Create a grouped bar chart comparing model performance metrics."""
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 8))

    metrics = ["accuracy", "precision", "recall", "f1"]
    colors = ["blue", "green", "orange", "red"]

    x_pos = range(len(forward_cycles_values))
    bar_width = 0.2

    for i, metric in enumerate(metrics):
        values = [results[fc][metric] for fc in forward_cycles_values]
        plt.bar(
            [x + i * bar_width for x in x_pos],
            values,
            bar_width,
            label=metric.capitalize(),
            color=colors[i],
            alpha=0.8,
        )

    plt.xlabel("Forward Cycles")
    plt.ylabel("Score")
    plt.title("Model Performance Comparison: Forward Cycles vs Evaluation Metrics")
    plt.xticks([x + bar_width * 1.5 for x in x_pos], forward_cycles_values)
    plt.legend()
    plt.ylim(0, 1)

    for i, metric in enumerate(metrics):
        values = [results[fc][metric] for fc in forward_cycles_values]
        for j, value in enumerate(values):
            plt.text(
                j + i * bar_width,
                value + 0.01,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    plt.show()


def print_comparison_summary(results, forward_cycles_values):
    """Print a formatted comparison summary of results."""
    print("\n" + "=" * 60)
    print("FINAL COMPARISON SUMMARY")
    print("=" * 60)
    for fc in forward_cycles_values:
        print(f"Forward Cycles = {fc}:")
        print(f"  Accuracy:  {results[fc]['accuracy']:.4f}")
        print(f"  Precision: {results[fc]['precision']:.4f}")
        print(f"  Recall:    {results[fc]['recall']:.4f}")
        print(f"  F1 Score:  {results[fc]['f1']:.4f}")
        print("-" * 40)
