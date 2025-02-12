import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle

from fit import BioVarFitter

# Specify outcome variable
outcome = "Hb"

# Define paths based on outcome
data_folder = "data"
output_base = f"results/{outcome}"
output_dirs = {
    "models": os.path.join(output_base, "models"),
    "plots": os.path.join(output_base, "plots"),
    "coefficients": os.path.join(output_base, "coefficients"),
}

# Ensure output directories exist
for path in output_dirs.values():
    os.makedirs(path, exist_ok=True)

# Loop over data files in the data folder
for filename in os.listdir(data_folder):
    if filename.endswith(".feather"):
        file_path = os.path.join(data_folder, filename)
        print(f"Processing: {file_path}")

        # Read data file
        df = pd.read_feather(file_path)
        df = df.dropna(subset=[outcome])  # Ensure no NaNs in the outcome variable

        # Fit model
        bvf = BioVarFitter(
            ["hour_continuous", "month", "year"],
            [24, 12, None],
            df=df,
            covariate_labels=["Age"],
            ylabel=outcome,
        )
        bvf.fit(bootstraps=10)

        # Remove .feather from filename
        base_filename = os.path.splitext(filename)[0]

        # Save the fitted model
        model_filename = os.path.join(output_dirs["models"], f"{base_filename}.pkl")
        with open(model_filename, "wb") as f:
            pickle.dump(bvf, f)
        print(f"Saved model to {model_filename}")

        # # Generate and save plots
        # f, axs = plt.subplots(1, 3, figsize=(12, 5))
        # for ax, label in zip(axs, ['hour', 'month', 'year']):
        #     t, pred_mean, pred_std, y, yerr = bvf.compute_mean_binned_prediction_vs_t(label)
        #     pl = ax.plot(t, pred_mean, 'C0-')
        #     ax.fill_between(
        #         t,
        #         pred_mean - pred_std,
        #         pred_mean + pred_std,
        #         color=pl[0].get_color(),
        #         alpha=0.2,
        #     )
        #     ax.errorbar(t, y, yerr=yerr, marker='o', color='k', ls='')
        #     ax.set_xlabel(label)
        #     ax.set_ylabel(f"mean {outcome}")

        # plt.tight_layout()

        # # Save the plot
        # plot_filename = os.path.join(output_dirs["plots"], f"{base_filename}.png")
        # plt.savefig(plot_filename, dpi=300)
        # plt.close()
        # print(f"Saved plot to {plot_filename}")

        f, axs = plt.subplots(1, 3, figsize=(12, 5))

        # Extract coefficients
        coefs = bvf.get_coefs()

        # Loop through different labels and periods
        for ax, (label, period) in zip(
            axs, [("hour_continuous", 24), ("month", 12), ("year", None)]
        ):
            # Compute mean binned predictions
            t, pred_mean, pred_std, y, yerr = bvf.compute_mean_binned_prediction_vs_t(
                label
            )

            # Plot model predictions
            pl = ax.plot(t, pred_mean, "C0-")
            ax.fill_between(
                t,
                pred_mean - pred_std,
                pred_mean + pred_std,
                color=pl[0].get_color(),
                alpha=0.2,
            )
            ax.errorbar(t, y, yerr=yerr, marker="o", color="k", ls="")

            # Only plot periodic curve if period is defined and coefficients exist
            if period is not None:
                cos_key = f"cos_{label}_{period}"
                sin_key = f"sin_{label}_{period}"

                # Check if the coefficients exist
                if cos_key in coefs and sin_key in coefs:
                    intercept = coefs["intercept"]
                    amplitude, phase = bvf.get_amplitude_phase(label, period)

                    def cos_func(x, period, phase):
                        return np.cos(2 * np.pi * (x - phase) / period)

                    t_smooth = np.linspace(t.min(), t.max(), 200)
                    month_pred = intercept + amplitude * cos_func(
                        t_smooth[:, None], period, phase
                    )
                    ax.plot(t_smooth, month_pred.mean(axis=1), color="r")
                    ax.fill_between(
                        t_smooth,
                        np.percentile(month_pred, 2.5, axis=1),
                        np.percentile(month_pred, 97.5, axis=1),
                        color="r",
                        alpha=0.4,
                    )

                else:
                    print(
                        f"Skipping periodic curve for {label} (Missing {cos_key} or {sin_key})"
                    )

            # Set axis labels and legend
            ax.set_xlabel(label)
            ax.set_ylabel(f"mean {outcome}")
            ax.legend()

        # Adjust layout
        plt.tight_layout()

        # Save the plot
        plot_filename = os.path.join(output_dirs["plots"], f"{base_filename}.png")
        plt.savefig(plot_filename, dpi=300)
        plt.close()
        print(f"Saved plot to {plot_filename}")
