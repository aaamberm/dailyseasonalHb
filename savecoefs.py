import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define paths
outcome = "logFer" 
models_dir = f"results/{outcome}/models"
coefficients_dir = f"results/{outcome}/coefficients"
plots_dir = f"results/{outcome}/plots"

# Ensure output directories exist
os.makedirs(coefficients_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

nsigma = 2  # Significance threshold

# Process all model files
for model_file in os.listdir(models_dir):
    if model_file.endswith(".pkl"):
        model_path = os.path.join(models_dir, model_file)
        
        # Load the model
        with open(model_path, "rb") as f:
            bvf = pickle.load(f)

        # Extract coefficients
        coefs = bvf.get_coefs()
        
        # Convert coefficients to a DataFrame and save as Feather
        coef_df = pd.DataFrame.from_dict(coefs)
        coef_filename = os.path.splitext(model_file)[0] + ".feather"
        coef_path = os.path.join(coefficients_dir, coef_filename)
        coef_df.to_feather(coef_path)
        print(f"Saved coefficients to {coef_path}")

        # Extract amplitude and phase
        amplitude, phase = bvf.get_amplitude_phase('hour_continuous', 24)
        
        # Save amplitude and phase as Feather
        amp_phase_df = pd.DataFrame({'amplitude': amplitude, 'phase': phase})
        amp_phase_filename = os.path.splitext(model_file)[0] + "_amp_phase.feather"
        amp_phase_path = os.path.join(coefficients_dir, amp_phase_filename)
        amp_phase_df.to_feather(amp_phase_path)
        print(f"Saved amplitude and phase to {amp_phase_path}")

        # Plot histograms for coefficients
        fig, axes = plt.subplots(3, 3, figsize=(12, 12))
        axes = axes.flatten()

        for key, ax in zip(coefs.keys(), axes):
            ax.set_title(key)
            mean = np.mean(coefs[key])
            std = np.std(coefs[key])

            # Check significance
            color = 'r' if np.abs(mean / std) > nsigma else 'b'

            ax.hist(
                coefs[key],
                bins=20,
                density=True,
                label=f"{mean:.4f} ± {std:.4f}",
                color=color,
            )

            ax.axvline(0, ls=":", color="k")
            ax.legend()

        plt.tight_layout()

        # Save coefficient plot
        coef_plot_filename = os.path.splitext(model_file)[0] + "_coefficients.png"
        coef_plot_path = os.path.join(plots_dir, coef_plot_filename)
        plt.savefig(coef_plot_path, dpi=300)
        plt.close()
        print(f"Saved coefficient plot to {coef_plot_path}")

        # --- Separate Plot for Amplitude and Phase ---
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        # Amplitude plot
        axes[0].set_title("Amplitude (hour)")
        axes[0].hist(amplitude, bins=20, color='g', density=True)
        axes[0].axvline(np.mean(amplitude), ls="--", color="k", label="Mean")
        axes[0].legend()

        # Phase plot
        axes[1].set_title("Phase (hour)")
        axes[1].hist(phase, bins=20, color='m', density=True)
        axes[1].axvline(np.mean(phase), ls="--", color="k", label="Mean")
        axes[1].legend()

        plt.tight_layout()

        # Save amplitude & phase plot
        amp_phase_plot_filename = os.path.splitext(model_file)[0] + "_amplitude_phase.png"
        amp_phase_plot_path = os.path.join(plots_dir, amp_phase_plot_filename)
        plt.savefig(amp_phase_plot_path, dpi=300)
        plt.close()
        print(f"Saved amplitude and phase plot to {amp_phase_plot_path}")
