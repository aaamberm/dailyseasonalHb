"""
Fit daily Hb variation
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


from sklearn.linear_model import LinearRegression

from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline

from sklearn.utils import resample
from tqdm import tqdm

from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    validate_data,
)
from scipy.sparse import csr_matrix


def cos_func(x, period=24):
    return np.cos(2 * np.pi * x / period)


def sin_func(x, period=24):
    return np.sin(2 * np.pi * x / period)


class TimeFeaturesExtractor(BaseEstimator, TransformerMixin):
    """extract features from datetime in pandas dataframe"""

    def __init__(self, key="DonatieDateTime", features_to_extract=["hour"]):
        """

        Args:
            key (str, optional): key that contains datetime in pandas df. Defaults to 'DonatieDateTime'.
            features_to_extract (list, optional): features to extract see: https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#time-date-components. Defaults to ['hour'].
        """
        self.key = key
        self.features_to_extract = features_to_extract

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()  # need to copy here
        dt = X[self.key]
        self.feature_names_in_ = X.columns
        for feat in self.features_to_extract:
            if feat == "hour_continuous":
                # take the hour with decimals, this can be nice for plotting
                X.loc[:, feat] = (dt - dt.dt.normalize()) / pd.Timedelta("1 hour")
                # TODO: continuous for hour is possible, but what about month/year etc.
            else:
                X.loc[:, feat] = getattr(dt.dt, feat)
        X.drop(self.key, axis=1, inplace=True)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.features_to_extract


class TrigTimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Get cos, sin of timefeature"""

    def __init__(self, features, periods):
        """
        Args:
            features (list): list with features to take cos/sin of
            periods (list): periods with same len as features, cave: units
        """
        self.features = features
        self.periods = periods
        assert len(self.features) == len(self.periods)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # X = X.copy() #no need for copy
        self.feature_names_in_ = X.columns
        for feat, period in zip(self.features, self.periods):
            X.loc[:, f"cos_{feat}_{period}"] = cos_func(X[feat], period)
            X.loc[:, f"sin_{feat}_{period}"] = sin_func(X[feat], period)

        X.drop(self.features, axis=1, inplace=True)
        return X

    def get_feature_names_out(self, input_features=None):
        features = []
        for feat, period in zip(self.features, self.periods):
            features.append(f"cos_{feat}")
            features.append(f"sin_{feat}")
        return features


class BootstrapLinearRegression(BaseEstimator, TransformerMixin):
    def __init__(self, nboot=10):
        self.lr = LinearRegression()
        self.nboot = nboot
        self.lr_list = []

    def transform(self, X, y=None):
        return X

    def fit_transform(self, X, y=None):
        return X

    def fit(self, X, y, sample_weight=None):
        if self.nboot > 0:
            for i in tqdm(range(self.nboot)):
                lr = LinearRegression(copy_X=False)
                if sample_weight is not None:
                    X_, y_, sw = resample(X, y, sample_weight)
                else:
                    sw = sample_weight
                    X_, y_ = resample(X, y)
                lr.fit(X_, y_, sample_weight=sw)
                self.lr_list.append(lr)

        self.lr.fit(X, y, sample_weight=sample_weight)  # on full dataset
        self._is_fitted = True

    def get_intercept_and_coefs(self, full=False):
        if self.nboot > 0 and not full:
            intercepts = []
            coefs = []
            for i in range(self.nboot):
                coefs.append(self.lr_list[i].coef_)
                intercepts.append(self.lr_list[i].intercept_)

            return np.array(intercepts), np.array(coefs)
        else:
            return self.lr.intercept_, self.lr.coef_

    def predict(self, X, full=False):
        # full: return only fitted on full dataset, not bootstraps
        if self.nboot == 0 or full:
            return self.lr.predict(X)
        else:
            # check_is_fitted(self)

            out = np.empty((self.nboot, len(X)))
            X = validate_data(
                self, X.values, accept_sparse=["csr", "csc", "coo"], reset=False
            )

            for i in range(self.nboot):
                lr = self.lr_list[i]
                out[i] = X @ lr.coef_ + lr.intercept_
            return out
            # X = csr_matrix(X)
            # return np.array([self.lr_list[i].predict(X) for i in range(self.nboot)])

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_is_fitted") and self._is_fitted


def create_pipe(
    time_features, periods, covariate_labels=[], scale_covariates=True, bootstraps=0
):
    trig_features = []
    periods_trig = []
    covariate_labels_copy = covariate_labels.copy()
    try:
        assert len(time_features) == len(periods)
    except AssertionError as e:
        print(
            "Make sure len(features) == len(periods), if 'year' set period entry to None"
        )
        raise e

    for i, key in enumerate(time_features):
        if periods[i] is not None:
            trig_features.append(key)
            periods_trig.append(periods[i])
        else:
            covariate_labels_copy.append(key)  # only for year

    assert len(trig_features) == len(periods_trig)
    if scale_covariates:
        scaler = StandardScaler()
    else:
        scaler = FunctionTransformer(lambda x: x)

    scaler.set_output(transform="pandas")
    column_transformer = ColumnTransformer(
        [("scaler", scaler, covariate_labels_copy)],
        remainder="passthrough",
        # force_int_remainder_cols=False,
        verbose_feature_names_out=False,
    )
    column_transformer.set_output(transform="pandas")
    pipe = Pipeline(
        [
            ("time_feats", TimeFeaturesExtractor(features_to_extract=time_features)),
            ("trig_feats", TrigTimeFeatureExtractor(trig_features, periods_trig)),
            ("ct", column_transformer),
            ("lr", BootstrapLinearRegression(nboot=bootstraps)),
        ],
    )
    return pipe


def create_X_y(df, date_label="DonatieDateTime", covariate_labels=[], ylabel="Hb"):
    X_labels = [date_label] + covariate_labels
    X = df[X_labels]
    try:
        y = df[ylabel]
    except KeyError:
        print(f"Could not find {ylabel} in df setting y=None")
        y = None
    return X, y


def get_amplitude_phase(k1, k2, period):
    # such that:
    # k1 + cos(2*pi*x/period) + k2 * sin(2*pi*x/period) = ampl*cos(2*pi*(x-phi)/period)
    # and the peak is at phase
    ampl = (k1**2 + k2**2) ** 0.5
    phase = np.arctan2(k2, k1) * period / (2 * np.pi)
    # make sure hours are increasing in regular order (or month etc.)
    phase = np.where(k2 > 0, phase, period + phase)
    return ampl, phase


def calculate_zeros(phase, period):
    out = []
    for n in [-3, -1, 1, 3]:
        x = phase + n * period / 4
        if x > 0 and x < period:
            out.append(x)
    return out


#TODO: add comparison with linear model (without trig features) to see if trig features are significant
#TODO: add comparison with model with temperature and with daylight instead of month
#TODO: add year/age to summary output

class BioVarFitter(object):
    """Object for fitting biological variation of Hb

    Call signature: BioVarFitter(['hour', 'month'], [24, 12], covariate_labels=['Age'], df)
    """

    def __init__(
        self,
        time_features,
        periods,
        covariate_labels=None,
        df=None,
        date_label="DonatieDateTime",
        ylabel="Hb",
    ):
        """init object with desired time features to extract and periods and
        possibly covariates. dataframe is optional, so that you can always
        later give the data

        Args:
            time_features (list): list of strings of time features as time/date components
                from https://pandas.pydata.org/docs/user_guide/timeseries.html#time-date-components
                e.g. ['hour', 'month', 'year'], if 'year' then period can be set to None and will be ignored
            periods (list): list of ints of periods that correspond to time_features, should be same size as time_features
                e.g. [24, 12, None] for above example
            covariate_labels (list, optional): list of strings of variables to use as covariates, e.g. ['Age']. Defaults to None.
            df (pandas.DataFrame, optional): pandas dataframe with data, can always set later. Defaults to None.
            date_label (str, optional): label of DateTime label in df. Defaults to "DonatieDateTime".
            ylabel (str, optional): label of y value. Defaults to "Hb".

        """
        self.time_features = time_features
        self.periods = periods
        self.dict_time_periods = dict(zip(self.time_features, self.periods))
        if covariate_labels is None:
            self.covariate_labels = []
        else:
            self.covariate_labels = covariate_labels
        self.pipe = create_pipe(
            self.time_features,
            self.periods,
            self.covariate_labels,
            scale_covariates=True,
        )
        self.ylabel = ylabel
        self.date_label = date_label
        if df is not None:
            self.X, self.y = create_X_y(
                df,
                self.date_label,
                covariate_labels=self.covariate_labels,
                ylabel=self.ylabel,
            )

    def create_X_y(self, df):
        return create_X_y(
            df,
            date_label=self.date_label,
            covariate_labels=self.covariate_labels,
            ylabel=self.ylabel,
        )

    def get_X_time_feats(self, X=None):
        if X is None:
            X = self.X
        return self.pipe[:1].transform(X)
        # return self.pipe[:1].fit_transform(X)

    def get_X_trig_feats(self, X=None):
        if X is None:
            X = self.X
        return self.pipe[:2].transform(X)
        # return self.pipe[:2].fit_transform(X)

    def get_X_scaled(self, X=None):
        if X is None:
            X = self.X
        return self.pipe[:3].transform(X)
        # return self.pipe[:3].fit_transform(X)

    def fit(self, X=None, y=None, sample_weight=None, bootstraps=0):
        """Fit pipeline

        Args:
            X (pandas.DataFrame, optional): dataframe with datetime and covariates, time/trig features will be created in pipeline. Defaults to None.
            y (pandas.Dataframe or numpy array, optional): predicted value default is "Hb". Defaults to None.
            sample_weight (numpy array, optional): sample weights to be used in fitting. Defaults to None.
            bootstraps (int, optional): Number of bootstraps to use in the LinearRegression, 0= no bootstraps. Defaults to 0.

        Returns:
            fitted skearn pipeline
        """
        self.pipe["lr"].nboot = bootstraps
        if X is not None:
            self.X = X
        if y is not None:
            self.y = y
        return self.pipe.fit(self.X, self.y, lr__sample_weight=sample_weight)

    def predict(self, X=None, full=False):
        "Predict Sklearn style"

        if X is None:
            X = self.X
        return self.pipe.predict(X, full=full)

    def get_coefs(self, full=False):
        """Get coefficients from linearregression, if
        bootstraps then all bootstrap samples are returned
        if full: do not return bootstraps, only the fitted on full dataset

        Returns:
            dict
        """
        feature_names_out = self.pipe[
            "ct"
        ].get_feature_names_out()  # somehow on pipe this does not work
        intercept, coefs = self.pipe["lr"].get_intercept_and_coefs(full=full)
        if self.pipe["lr"].nboot > 0:
            coefs = dict(zip(feature_names_out, coefs.T))
        else:
            coefs = dict(zip(feature_names_out, coefs))
        coefs["intercept"] = intercept

        return coefs

    def get_hour_name_feature(self):
        for time_feature in self.time_features:
            if "hour" in time_feature:
                return time_feature
        return False

    def compute_mean_binned_prediction_vs_t(
        self, time_feature, df=None, ylabel=None, smooth=True, bins=None
    ):
        """Compute the mean of the predidction as a function of a time feature
        For example if time_feature='hour' then the mean prediction for every hour
        is computed.
        TODO: what if you want half hour bins? or smaller?

        Args:
            time_feature (string): e.g. 'hour', 'month', should be available in self.time_features
            df (pandas.DataFrame, optional): specify custom pandas dataframe with datetimes. Defaults to None.
            ylabel (str, optional): Defaults to "Hb". Defaults to None.

        Returns:
            numpy array: t, pred_mean, pred_std, t_data, y_mean, y_std
                Mean in bins of t, if y is not available it is set to None
        """
        assert time_feature in self.time_features + self.covariate_labels

        if df is not None:
            X, y = create_X_y(df, ylabel=ylabel)
        else:
            X = self.X
            y = self.y

        df = self.get_X_time_feats(X)

        if smooth:
            pred = self.predict(
                full=True
            )  # only get full, not all bootstraps, saves time!
            df["pred"] = pred
            if bins is not None:
                df_gb = df.groupby(pd.cut(df[time_feature], bins))
            else:
                df_gb = df.groupby(time_feature)
            t_pred, pred_mean = df_gb["pred"].mean().reset_index().values.T
            scaling = np.mean(pred_mean)
            # Create new dataframe with smooth xs
            # and then fill other columsn with mean of original data
            # always scale with original groupby as above to match them...
            nt = 100
            xs = np.linspace(df[time_feature].min(), df[time_feature].max(), nt)
            X_s = pd.DataFrame({time_feature: xs})

            for col in df.columns:
                if col not in X_s.columns:
                    # if col in self.time_features:
                    # set at where cos(x) = 0 -> phase + pi/2
                    #     X_s[col] = (
                    #         self.get_amplitude_phase(col, self.dict_time_periods[col])[
                    #             1
                    #         ]
                    #         + self.dict_time_periods[col] / 4
                    #     )
                    # else:
                    X_s[col] = df[col].mean()  # above is not necessary...

            pred = self.pipe[1:].predict(X_s)
            # scale the prediction smooth with the mean of the actual prediction, hope this works in all cases...:)
            pred *= scaling / np.mean(pred)
            t_pred = xs

            if self.pipe["lr"].nboot > 0:
                pred_mean = pred.mean(axis=0)
                pred_std = pred.std(axis=0)
            else:
                pred_mean = pred
                pred_std = 0
        else:
            pred = self.predict()  # here we do want to get all bootstrapped ones
            if self.pipe["lr"].nboot > 0:
                pred_mean = pred.mean(axis=0)
                pred_var = pred.var(axis=0)
            else:
                pred_mean = pred
                pred_var = 0

            df["pred_mean"] = pred_mean
            df["pred_var"] = pred_var

            # have to do this again...
            if bins is not None:
                df_gb = df.groupby(pd.cut(df[time_feature], bins))
            else:
                df_gb = df.groupby(time_feature)

            t_pred, pred_mean, pred_var = (
                df_gb[["pred_mean", "pred_var"]].mean().reset_index().values.T
            )
            if bins is not None:
                t_pred = np.array([t.mid for t in t_pred], dtype="float")

            pred_mean = np.array(pred_mean, dtype="float")
            pred_std = np.sqrt(np.array(pred_var, dtype="float"))

        # bin data
        if y is not None:
            df[self.ylabel] = y
            if bins is not None:
                df_gb = df.groupby(pd.cut(df[time_feature], bins))
            else:
                df_gb = df.groupby(time_feature)

            t_data, y_mean = df_gb[self.ylabel].mean().reset_index().values.T
            _, y_std = df_gb[self.ylabel].std().reset_index().values.T
            _, n = df_gb[self.ylabel].count().reset_index().values.T
            
            # y_std = np.where(n>1, y_std / n**0.5, np.nan)
            y_std = np.divide(y_std, n**0.5, out=np.ones_like(y_std)*np.nan, where=n > 1)
            if bins is not None:
                t_data = np.array([t.mid for t in t_data], dtype="float")

        else:
            y_mean = None
            y_std = None
            t_data = None

        return t_pred, pred_mean, pred_std, t_data, y_mean, y_std

    def get_amplitude_phase(self, time_feature, period, coefs=None, full=False):
        """Return ampl and phase of time_feature, if bootstraps return all samples
        if full: return only fitted on full dataset, not bootstraps"""
        if coefs is None:
            coefs = self.get_coefs(full=full)

        ampl, phase = get_amplitude_phase(
            coefs[f"cos_{time_feature}_{period}"],
            coefs[f"sin_{time_feature}_{period}"],
            period,
        )
        return ampl, phase
    
    def compute_residuals(self, X=None, y=None):
        pred = self.predict(X=X)
        # if self.pipe["lr"].nboot > 0:
        #     pred_mean = pred.mean(axis=0)
        # else:
        #     pred_mean = pred
        if y is None:
            y = self.y
        residuals = pred - np.broadcast_to(y, pred.shape)
        return residuals
    
    def compute_mse(self, X=None, y=None):
        residuals = self.compute_residuals(X=X, y=y)
        mse = np.mean(residuals ** 2, axis=-1)
        return mse
    
    def compute_aic(self, X=None, y=None):
        mse = self.compute_mse(X=X, y=y)
        if y is None:
            y = self.y
        n = len(y)
        k = len(self.get_coefs(full=True))  # number of parameters
        aic = n * np.log(mse) + 2 * k
        return aic


def plot_and_export_label(
    bvf, label, ax=None, plot_color="k", ylabel="Hb", output_file=None, bins=None, only_smooth=False
):
    if ax is None:
        f, ax = plt.subplots(1)

    t_smooth, pred_mean_smooth, pred_std_smooth, _, _, _ = (
        bvf.compute_mean_binned_prediction_vs_t(label, smooth=True, bins=None)
    )
    if not only_smooth:
        t, pred_mean, pred_std, t_data, y_mean, y_std = (
            bvf.compute_mean_binned_prediction_vs_t(label, smooth=False, bins=bins)
        )

    if output_file is not None:
        # print(f"Saving at {output_file}...csv")
        df_data = pd.DataFrame(
            {
                label: t_data,
                "Hb_mean": y_mean,
                "Hb_std": y_std,
                "Hb_pred_mean": pred_mean,
                "Hb_pred_std": pred_std,
            }
        )
        df_pred_smooth = pd.DataFrame(
            {
                label: t_smooth,
                "Hb_pred_mean": pred_mean_smooth,
                "Hb_pred_std": pred_std_smooth,
            }
        )

        # df_data.to_csv(f"{output_file}_plot_{label}_mean_data_and_pred.csv")
        # df_pred_smooth.to_csv(f"{output_file}_plot_{label}_pred_smooth.csv")
        with pd.ExcelWriter(f"{output_file}_plot_{label}_data_and_pred_and_smooth.xlsx") as writer:  
            df_data.to_excel(writer, sheet_name='data_and_pred', index=False)
            df_pred_smooth.to_excel(writer, sheet_name='pred_smooth', index=False)

    ax.plot(t, pred_mean, color=plot_color)
    ax.fill_between(
        t,
        pred_mean - pred_std,
        pred_mean + pred_std,
        color=plot_color,
        alpha=0.2,
    )
    ax.plot(t_smooth, pred_mean_smooth, color=plot_color)
    ax.fill_between(
        t_smooth,
        pred_mean_smooth - pred_std_smooth,
        pred_mean_smooth + pred_std_smooth,
        color=plot_color,
        alpha=0.2,
    )
    if not only_smooth:
        ax.errorbar(t_data, y_mean, yerr=y_std, marker="o", color="k", ls="")

    ax.set_xlabel(label)
    ax.set_ylabel(f"Mean {ylabel}")


def plot_and_export(
    bvf, labels=None, plot_color="C0", ylabel="Hb [mmol/L]", output_file=None, only_smooth=False
):
    if labels is None:
        labels = bvf.time_features + bvf.covariate_labels

    f, axs = plt.subplots(1, len(labels), figsize=(len(labels) * 4, 5))

    for ax, label in zip(axs, labels):
        if label == "Age":
            bins = [0, 20, 30, 40, 50, 60, 70, 100]
        else:
            bins = None
        plot_and_export_label(
            bvf,
            label,
            ax=ax,
            plot_color=plot_color,
            ylabel=ylabel,
            output_file=output_file,
            bins=bins,
            only_smooth=only_smooth
        )


# if __name__ == "__main__":

# df = pd.read_parquet(
#     "/mnt/c/Users/potha01m/data/processed_data/all_volbloed.parquet",
#     columns=[
#         "KeyID",
#         "Hb",
#         "DonatieDateTime",
#         "Donatiecentrumcode",
#         "Geboortedatum",
#         "Geslacht",
#         "Donatiesoortcode",
#         # "Donatie_Tijd_Start",
#         # "Donatie_Tijd_Eind",
#         # "RegistratieTijd",
#     ],
#     filters=[
#         [
#             ("DonatieDateTime", ">", pd.to_datetime("2011-01-01")),
#             # ("DonatieDateTime", ">", pd.to_datetime("2010-01-01")),
#             ("Donatiesoortcode", "==", "N"),
#             # ('Donatiecentrumcode', 'not in', ['AD190', 'AD191', 'AD194']),
#         ]
#     ],
# )
# df["Hb"] = df["Hb"].mask((df["Hb"] < 4) | (df["Hb"] > 13))
# df["hour_since_midnight"] = (
#     df["DonatieDateTime"] - df["DonatieDateTime"].dt.normalize()
# ) / pd.Timedelta("1 hour")
# df = df.query("~Hb.isna()")
# # df.drop('DonatieDateTime', axis=1, inplace=True)
# df = df.query(
#     "hour_since_midnight > 8 & hour_since_midnight < 21 & Geslacht == 'F'"
# )  # .sample(100000)
