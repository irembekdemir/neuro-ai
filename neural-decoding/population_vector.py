import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RNG = np.random.default_rng(42)
N_NEURONS = 32
N_TRIALS = 500
BASELINE = 8.0
GAIN = 12.0


def generate_population(preferred_directions, directions):
    """Generate Poisson-distributed spike counts for all trials."""
    preferred = preferred_directions[:, np.newaxis]
    trial_directions = directions[np.newaxis, :]

    tuning = np.maximum(
        BASELINE + GAIN * np.cos(trial_directions - preferred),
        0.0,
    )
    return RNG.poisson(tuning.T)


def population_vector_decode(spike_counts, preferred_directions):
    """Decode a direction from spike counts and preferred directions."""
    preferred_vectors = np.column_stack(
        (np.cos(preferred_directions), np.sin(preferred_directions))
    )
    decoded_vectors = spike_counts @ preferred_vectors

    decoded_directions = np.arctan2(
        decoded_vectors[:, 1], decoded_vectors[:, 0]
    )
    decoded_directions = np.mod(decoded_directions, 2 * np.pi)
    return decoded_directions, decoded_vectors


def circular_error(true_directions, decoded_directions):
    """Return absolute circular errors in degrees."""
    errors = np.angle(
        np.exp(1j * (decoded_directions - true_directions))
    )
    return np.degrees(np.abs(errors))


def plot_population_vectors(
    true_directions,
    decoded_directions,
    decoded_vectors,
    output_path,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(np.degrees(true_directions), np.degrees(decoded_directions), s=8, alpha=0.5)
    axes[0].plot([0, 360], [0, 360], "r--", label="Perfect decoding")
    axes[0].set(xlim=(0, 360), ylim=(0, 360), xlabel="True direction (degrees)",
                ylabel="Decoded direction (degrees)", title="True vs. decoded direction")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].legend()

    center = (0, 0)
    for index in range(25):
        vector = decoded_vectors[index]
        true_angle = true_directions[index]
        true_vector = np.array([np.cos(true_angle), np.sin(true_angle)])
        axes[1].arrow(*center, *true_vector, color="black", alpha=0.35,
                      head_width=0.04, length_includes_head=True)
        axes[1].arrow(*center, *vector / np.linalg.norm(vector), color="tab:red", alpha=0.65,
                      head_width=0.04, length_includes_head=True)

    axes[1].set_xlim(-1.2, 1.2)
    axes[1].set_ylim(-1.2, 1.2)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set(xlabel="x", ylabel="y", title="Population vectors (black: true, red: decoded)")
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].axvline(0, color="gray", linewidth=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_tuning_curves(preferred_directions, output_path):
    directions = np.linspace(0, 2 * np.pi, 360)
    fig, ax = plt.subplots(figsize=(9, 5))

    for preferred in preferred_directions:
        rates = np.maximum(BASELINE + GAIN * np.cos(directions - preferred), 0)
        ax.plot(np.degrees(directions), rates, linewidth=0.7, alpha=0.45)

    ax.set(xlabel="Movement direction (degrees)", ylabel="Mean firing rate (Hz)",
           title="Synthetic neuron tuning curves")
    ax.set_xlim(0, 360)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    preferred_directions = np.linspace(0, 2 * np.pi, N_NEURONS, endpoint=False)
    true_directions = RNG.uniform(0, 2 * np.pi, N_TRIALS)
    spike_counts = generate_population(preferred_directions, true_directions)

    decoded_directions, decoded_vectors = population_vector_decode(
        spike_counts,
        preferred_directions,
    )
    errors = circular_error(true_directions, decoded_directions)

    print(f"Neurons: {N_NEURONS}")
    print(f"Trials: {N_TRIALS}")
    print(f"Mean circular error: {errors.mean():.2f} degrees")
    print(f"Median circular error: {np.median(errors):.2f} degrees")

    output_dir = Path(__file__).parent / "plots"
    output_dir.mkdir(exist_ok=True)

    plot_population_vectors(
        true_directions,
        decoded_directions,
        decoded_vectors,
        output_dir / "population_vectors.png",
    )
    plot_tuning_curves(
        preferred_directions,
        output_dir / "tuning_curves.png",
    )

    print(f"Plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
