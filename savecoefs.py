import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define paths
outcome = "logFer" 
models_dir = f"results/{outcome}/models"
coefficients_dir = f"results/{outcome}/coefficients"
plots_dir = f"results/{outcome}/coefficients"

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
        
        # Convert coefficients to a DataFrame
        coef_df = pd.DataFrame.from_dict(coefs)

        # Save coefficients as Feather
        coef_filename = os.path.splitext(model_file)[0] + ".feather"
        coef_path = os.path.join(coefficients_dir, coef_filename)
        coef_df.to_feather(coef_path)
        print(f"Saved coefficients to {coef_path}")

        # Plot histograms
        f, axes = plt.subplots(3, 3, figsize=(12, 12))
        axes = axes.flatten()

        for key, ax in zip(coefs.keys(), axes):
            ax.set_title(key)
            mean = np.mean(coefs[key])
            std = np.std(coefs[key])

            # Check which parameters are significantly different from zero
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

        # Save plot
        plot_filename = os.path.splitext(model_file)[0] + "_coefficients.png"
        plot_path = os.path.join(plots_dir, plot_filename)
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved plot to {plot_path}")
