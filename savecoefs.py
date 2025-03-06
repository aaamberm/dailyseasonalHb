import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define paths
outcome = "Hb" #change to Hb or logFer as needed
models_dir = f"results/{outcome}/models"
coefficients_dir = f"results/{outcome}/coefficients"
plots_dir = f"results/{outcome}/plots" 
txt_dir = f"results/{outcome}/txt"

# Ensure output directories exist
os.makedirs(coefficients_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)
os.makedirs(txt_dir, exist_ok=True)

nsigma = 2  # Significance threshold

# Set color and labels based on outcome
color = 'r' if outcome == "logFer" else 'b'
xlabel_units = "log10 ng/ml" if outcome == "logFer" else "mmol/L"

# Set title
dataset_titles = {
    "females": "All Females",
    "females_a45": "Females Aged 45+",
    "females_a60": "Females Aged 60+",
    "females_openingtimes": "Females (excluding opening times)",
    "females_openingtimes2": "Females (excluding opening times2)",
    "females_u45": "Females Under 45",
    "females_u60": "Females Under 60",
    "males_a60": "Males Aged 60+",
    "males_openingtimes": "Males (excluding opening times)",
    "males_openingtimes2": "Males (excluding opening times2)",
    "males_u60": "Males Under 60"
}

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

        # Plot histograms for non-cos/sin coefficients
        filtered_coefs = {key: val for key, val in coefs.items() if "cos" not in key and "sin" not in key and "intercept" not in key}

        suptitle_text = dataset_titles.get(os.path.splitext(model_file)[0], "Dataset Not Found")  # Default if not in dict

        if filtered_coefs:  # Only proceed if there are coefficients to plot
            num_coefs = len(filtered_coefs)
            fig_width = max(5, num_coefs * 8)
            fig, axes = plt.subplots(1, num_coefs, figsize=(fig_width, 5), squeeze=False)
            fig.suptitle(f"{suptitle_text}", fontsize=16)
            axes = axes.flatten()

            for key, ax in zip(filtered_coefs.keys(), axes):
                ax.set_title(key)
                mean = np.mean(filtered_coefs[key])
                std = np.std(filtered_coefs[key])

                # Check significance
                alpha = 1 if np.abs(mean / std) > nsigma else 0.5

                ax.hist(
                    filtered_coefs[key],
                    bins=20,
                    density=True,
                    label=f"{mean:.4f} ± {std:.4f}",
                    color=color,
                    alpha=alpha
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

        # Extract amplitude and phase for different time scales
        time_scales = {'hour_continuous': 24, 'month': 12}
        
        for time_scale, period in time_scales.items():
            amplitude, phase = bvf.get_amplitude_phase(time_scale, period)
            
            # Save amplitude and phase as Feather
            amp_phase_df = pd.DataFrame({'amplitude': amplitude, 'phase': phase})
            amp_phase_filename = os.path.splitext(model_file)[0] + f"_{time_scale}_amp_phase.feather"
            amp_phase_path = os.path.join(coefficients_dir, amp_phase_filename)
            amp_phase_df.to_feather(amp_phase_path)
            print(f"Saved {time_scale} amplitude and phase to {amp_phase_path}")
            
            # Compute means and 95% CI
            amplitude_mean = np.mean(amplitude)
            amplitude_ci = 1.96 * np.std(amplitude) / np.sqrt(len(amplitude))
            phase_mean = np.mean(phase)
            phase_ci = 1.96 * np.std(phase) / np.sqrt(len(phase))
            intercept_mean = np.mean(coefs['intercept']) if 'intercept' in coefs else None
            intercept_ci = 1.96 * np.std(coefs['intercept']) / np.sqrt(len(coefs['intercept'])) if 'intercept' in coefs else None
            
            # Save to text file
            text_filename = os.path.splitext(model_file)[0] + f"_{time_scale}_summary.txt"
            text_path = os.path.join(txt_dir, text_filename)
            with open(text_path, 'w') as text_file:
                text_file.write(f"Summary for {time_scale} period")
                text_file.write(f"\nAmplitude: {amplitude_mean:.4f} +/- {amplitude_ci:.4f}")
                text_file.write(f"\nPhase: {phase_mean:.4f} +/-  {phase_ci:.4f}")
                if intercept_mean is not None:
                    text_file.write(f"\nIntercept: {intercept_mean:.4f} +/-  {intercept_ci:.4f}")
            
            print(f"Saved {time_scale} summary statistics to {text_path}")

            # --- Combined Plot for Amplitude, Phase, and Intercept ---
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(f"{suptitle_text}", fontsize=16)
            # Amplitude plot
            axes[0].set_title(f"Amplitude ({time_scale})")
            axes[0].hist(amplitude, bins=20, color=color, density=True)
            axes[0].axvline(np.mean(amplitude), ls="--", color="k", label="Mean")
            axes[0].set_xlabel(xlabel_units)
            axes[0].legend()

            # Phase plot
            axes[1].set_title(f"Phase ({time_scale})")
            axes[1].hist(phase, bins=20, color=color, density=True)
            axes[1].axvline(np.mean(phase), ls="--", color="k", label="Mean")
            axes[1].set_xlabel(f"{time_scale}")
            axes[1].legend()
            
            # Intercept plot
            if 'intercept' in coefs:
                axes[2].set_title(f"Intercept ({time_scale})")
                axes[2].hist(coefs['intercept'], bins=20, color=color, density=True)
                axes[2].axvline(np.mean(coefs['intercept']), ls="--", color="k", label="Mean")
                axes[2].set_xlabel(xlabel_units)
                axes[2].legend()

            plt.tight_layout()

            # Save combined amplitude, phase, and intercept plot
            combined_plot_filename = os.path.splitext(model_file)[0] + f"_{time_scale}_amplitude_phase_intercept.png"
            combined_plot_path = os.path.join(plots_dir, combined_plot_filename)
            plt.savefig(combined_plot_path, dpi=300)
            plt.close()
            print(f"Saved {time_scale} amplitude, phase, and intercept plot to {combined_plot_path}")