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
        bvf.fit(bootstraps=1000)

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

        
        def cos_func(x, period, phase):
            return np.cos(2 * np.pi * (x - phase) / period)


        f, axs = plt.subplots(1, 3, figsize=(12, 5))

        # Extract coefficients
        coefs = bvf.get_coefs()
        intercept = coefs["intercept"]

        # Loop through different labels and periods
        pred_mean_offset = {}
        labels = ["hour_continuous", "month", "year"]
        periods = [24, 12, None]
        preds = {}
        ts = {}
        for ax, (label, period) in zip(axs, zip(labels, periods)):
            # Compute mean binned predictions
            t, pred_mean, pred_std, t_data, y_mean, y_std = bvf.compute_mean_binned_prediction_vs_t(label, smooth=True)

            # Plot model predictions
            pl = ax.plot(t, pred_mean, "C0-")
            ax.fill_between(
                t,
                pred_mean - pred_std,
                pred_mean + pred_std,
                color=pl[0].get_color(),
                alpha=0.2,
            )
            ax.errorbar(t_data, y_mean, yerr=y_std, marker="o", color="k", ls="")
            t_smooth = np.linspace(t.min(), t.max()+1, 200) #+1 for end hour/month
            ts[label] = t_smooth
            if period is not None:
                cos_key = f"cos_{label}_{period}"
                sin_key = f"sin_{label}_{period}"

                # Check if the coefficients exist
                if cos_key in coefs and sin_key in coefs:
                    amplitude, phase = bvf.get_amplitude_phase(label, period)

                    preds[label] =  amplitude*cos_func(t_smooth[:, None], period, phase)
            else:
                scaler = bvf.pipe['ct']['scaler']
                scale = scaler.scale_[scaler.feature_names_in_ == label]
                mean = scaler.mean_[scaler.feature_names_in_ == label]
                preds[label] = coefs[label] * (t_smooth[:, None] - mean)/scale
                

        for ax, (label, period) in zip(axs, zip(labels, periods)):
            # Only plot periodic curve if period is defined and coefficients exist
            offset = 0
            pred = preds[label]
            for key in preds.keys():
                if key != label:
                    offset += preds[key].mean(axis=0)
                print(label, key, np.mean(offset))
            pred = intercept + pred + offset 
            # ax.plot(ts[label], pred.mean(axis=1), color="r")
            # ax.fill_between(
            #     ts[label],
            #     np.percentile(pred, 2.5, axis=1),
            #     np.percentile(pred, 97.5, axis=1),
            #     color="r",
            #     alpha=0.4,
            # )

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
