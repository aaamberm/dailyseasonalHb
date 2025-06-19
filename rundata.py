import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import argparse

from fit import BioVarFitter, plot_and_export

parser = argparse.ArgumentParser(description="Run BioVarFitter on datasets.")
parser.add_argument(
    "-outcome",
    type=str,
    default="Hb",
    choices=["Hb", "logFer"],
    help="Specify the outcome variable to analyze (Hb or logFer).",
)
parser.add_argument(
    "-data_folder",
    type=str,
    default="/home/mpothast/win/OneDrive - Sanquin/Daily variation/data",
)
parser.add_argument("-output_folder", type=str, default="./results/")

args = parser.parse_args()

# Specify outcome variable
outcome = args.outcome
print("Using outcome:", outcome)
data_folder = args.data_folder

output_base = f"{args.output_folder}/{outcome}"
print(f"Saving results at {output_base}")
output_dirs = {
    "models": os.path.join(output_base, "models"),
    "plots": os.path.join(output_base, "plots"),
    "coefficients": os.path.join(output_base, "coefficients"),
    "summary": os.path.join(output_base, "summary"),
}

# Ensure output directories exist
for path in output_dirs.values():
    os.makedirs(path, exist_ok=True)


# Identify male and female datasets based on filenames
male_files = [
    f
    for f in os.listdir(data_folder)
    if not "female" in f.lower() and f.endswith(".feather")
]
female_files = [
    f
    for f in os.listdir(data_folder)
    if "female" in f.lower() and f.endswith(".feather")
]


time_labels = ["hour_continuous", "month", "year"]
periods = [24, 12, None]
covariate_labels = ["Age"]
N_BOOTSTRAPS = 1000


# Function to process and plot each dataset
def process_and_plot(file_list, gender_key):
    from collections import defaultdict

    summary = defaultdict(list)

    for filename in file_list:
        file_path = os.path.join(data_folder, filename)
        summary["name"].append(filename)
        print(f"Processing: {file_path}")

        # Read data
        df = pd.read_feather(file_path)
        df = df.dropna(subset=[outcome])

        # Fit model

        bvf = BioVarFitter(
            time_labels,
            periods,
            df=df,
            covariate_labels=covariate_labels,
            ylabel=outcome,
        )
        bvf.fit(bootstraps=N_BOOTSTRAPS)

        # Save the fitted model
        base_filename = os.path.splitext(filename)[0]
        model_filename = os.path.join(output_dirs["models"], f"{base_filename}.pkl")
        with open(model_filename, "wb") as f:
            pickle.dump(bvf, f)
        print(f"Saved model to {model_filename}")

        plot_and_export(
            bvf, output_file=os.path.join(output_dirs["plots"], f"{base_filename}")
        )

        print("Saved plots at ", output_dirs["plots"])
        coefs = bvf.get_coefs()
        coefs_full = bvf.get_coefs(full=True)
        # TODO: save as excel files
        # Convert coefficients to a DataFrame and save as .csv
        coef_df = pd.DataFrame.from_dict(coefs)
        coef_filename = base_filename + ".csv"
        coef_path = os.path.join(output_dirs["coefficients"], coef_filename)
        coef_df.to_csv(coef_path)
        print(f"Saved coefficients to {coef_path}")

        for time_scale, period in bvf.dict_time_periods.items():
            if period is None:
                continue
            amplitude, phase = bvf.get_amplitude_phase(time_scale, period)
            # Save amplitude and phase as .csv
            amp_phase_df = pd.DataFrame({"amplitude": amplitude, "phase": phase})
            amp_phase_filename = base_filename + f"_{time_scale}_amp_phase.csv"
            amp_phase_path = os.path.join(
                output_dirs["coefficients"], amp_phase_filename
            )
            amp_phase_df.to_csv(amp_phase_path)
            print(f"Saved {time_scale} amplitude and phase to {amp_phase_path}")

            # Ampl and phase fitted on full dataset, no bootstraps
            amplitude_full, phase_full = bvf.get_amplitude_phase(
                time_scale, period, full=True
            )
            # Compute means and 95% CI
            amplitude_mean = np.mean(amplitude)
            amplitude_ci_low = np.percentile(amplitude, 2.5)
            amplitude_ci_high = np.percentile(amplitude, 97.5)
            phase_mean = np.mean(phase)
            phase_ci_low = np.percentile(phase, 2.5)
            phase_ci_high = np.percentile(phase, 97.5)
            measor_mean = np.mean(coefs["intercept"]) if "intercept" in coefs else None
            mesor_full = coefs_full["intercept"] if "intercept" in coefs_full else None
            mesor_ci_low = (
                np.percentile(coefs["intercept"], 2.5) if "intercept" in coefs else None
            )
            mesor_ci_high = (
                np.percentile(coefs["intercept"], 97.5)
                if "intercept" in coefs
                else None
            )

            summary[f"amplitude_{time_scale}_{period}"].append(amplitude_full)
            summary[f"amplitude_ci_low_{time_scale}_{period}"].append(amplitude_ci_low)
            summary[f"amplitude_ci_high_{time_scale}_{period}"].append(
                amplitude_ci_high
            )
            summary[f"phase_{time_scale}_{period}"].append(phase_full)
            summary[f"phase_ci_low_{time_scale}_{period}"].append(phase_ci_low)
            summary[f"phase_ci_high_{time_scale}_{period}"].append(phase_ci_high)
            if mesor_full is not None:
                summary[f"mesor_{time_scale}_{period}"].append(mesor_full)
                summary[f"mesor_ci_low_{time_scale}_{period}"].append(mesor_ci_low)
                summary[f"mesor_ci_high_{time_scale}_{period}"].append(mesor_ci_high)

            # Save to text file
            # text_filename = base_filename + f"_{time_scale}_summary.txt"
            # text_path = os.path.join(output_dirs['txt'], text_filename)
            # with open(text_path, 'w') as text_file:
            #     text_file.write(f"Summary for {time_scale} period")
            #     text_file.write(f"\nAmplitude: {amplitude_full:.4f} 95% CI [{amplitude_ci_low:.4f}, {amplitude_ci_high:.4f}]")
            #     text_file.write(f"\nPhase: {phase_full:.4f} 95% CI  [{phase_ci_low:.4f}, {phase_ci_high:.4f}[]")
            #     if intercept_full is not None:
            #         text_file.write(f"\nIntercept: {intercept_full:.4f} 95% CI  [{intercept_ci_low:.4f}, {intercept_ci_high:.4f}]")

            # print(f"Saved {time_scale} summary statistics to {text_path}")

    pd.DataFrame(summary).to_excel(
        os.path.join(output_dirs["summary"], f"summary_{gender_key}.xlsx"), index=False
    )
    print(f"Saved summary stats to {output_dirs['summary']}")


# Process male and female datasets separately with manually-set y-axis limits
process_and_plot(male_files, "males")
process_and_plot(female_files, "females")
