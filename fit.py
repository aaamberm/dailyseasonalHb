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


def cos_func(x, period=24):
    return np.cos(2 * np.pi * x / period)


def sin_func(x, period=24):
    return np.sin(2 * np.pi * x / period)


class TimeFeaturesExtractor(BaseEstimator, TransformerMixin):
    """extract features from datetime in pandas dataframe"""

    def __init__(self, key, features_to_extract=["hour"]):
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

    def fit(self, X, y):
        if self.nboot > 0:
            #TODO: njobs?
            for i in tqdm(range(self.nboot)):
                lr = LinearRegression()
                X_, y_ = resample(X, y)
                lr.fit(X_, y_)
                self.lr_list.append(lr)

        self.lr.fit(X, y)  # on full dataset

    def get_intercept_and_coefs(self):
        if self.nboot > 0:
            intercepts = []
            coefs = []
            for i in range(self.nboot):
                coefs.append(self.lr_list[i].coef_)
                intercepts.append(self.lr_list[i].intercept_)

            return np.array(intercepts), np.array(coefs)
        else:
            return self.lr.intercept_, self.lr.coef_

    def predict(self, X):
        if self.nboot > 0:
            out = []
            for i in range(self.nboot):
                out.append(self.lr_list[i].predict(X))
            return np.array(out)
        else:
            return self.lr.predict(X)


class TimeFeatureRegressionPipeline(object):
    """create pipeline for time feature regression"""
    def __init__(
        self,
        time_features,
        periods,
        date_label,
        y_label,
        covariate_labels=None,
        scale_covariates=True,
        bootstraps=0,
        verbose=True
    ):
        """_summary_

        Args:
            time_features (list): list of time features from pandas https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#time-date-components. e.g. ['hour', 'month']
            periods (list): corresponding periods e.g. [24, 12]
            date_label (str): key label for dataframe that contains datetime
            y_label (str): y label e.g. 'Hb'
            covariate_labels (list, optional): any covariates labeled in the dataframe that should be considered in fit. Defaults to None.
            scale_covariates (bool, optional): standardscale the covariates. Defaults to True.
            bootstraps (int, optional): number of bootstraps to run the fit. Defaults to 0.
            verbose (bool, optional): print some stuff or not. Defaults to True.
        """
        self.time_features = time_features
        self.periods = periods
        self.date_label = date_label
        self.y_label = y_label
        self.covariate_labels = covariate_labels
        if self.covariate_labels is None:
            self.covariate_labels = []
        self.scale_covariates = scale_covariates  # std scaler
        self.bootstraps = bootstraps
        self.X_labels = [self.date_label] + self.covariate_labels
        self.create_trig_features()
        self.create_pipe()
        self.coefs = None
        self.verbose = True
        self.pprint = print if self.verbose else lambda *a, **k: None


    def create_trig_features(self):
        self.trig_features = self.time_features.copy()
        if "year" in self.trig_features:
            self.trig_features.remove("year")
            self.covariate_labels += ["year"]

    def create_pipe(self):
        if self.scale_covariates:
            scaler = StandardScaler()
        else:
            scaler = FunctionTransformer(lambda x: x)
        self.pipe = Pipeline(
            [
                (
                    "time_feats",
                    TimeFeaturesExtractor(
                        key=self.date_label, features_to_extract=self.time_features
                    ),
                ),
                (
                    "trig_feats",
                    TrigTimeFeatureExtractor(self.trig_features, self.periods),
                ),
                (
                    "ct",
                    ColumnTransformer(
                        [("scaler", scaler, self.covariate_labels)],
                        remainder="passthrough",
                        force_int_remainder_cols=False,
                        verbose_feature_names_out=False,
                    ),
                ),
                ("lr", BootstrapLinearRegression(nboot=self.bootstraps)),
            ]
        )

    def create_X_y(self, df):
        X = df[self.X_labels]
        try:
            y = df[self.y_label]
        except KeyError:
            y = None
        return X, y

    def fit(self, df):
        X, y = self.create_X_y(df)
        self.pprint(f"Fitting {len(y)} data points with trig features = {self.trig_features}. Doing {self.bootstraps} bootstraps of the fit.")
        self.pipe.fit(X, y)
        self.coefs = self.get_coefs() #TODO get coefs of non bootstrapped fit
        self.pprint("...done")

    def predict(self, df):
        X, _ = self.create_X_y(df)
        return self.pipe.predict(X)

    def get_coefs(self):
        """Return the fitted coefficients from the bootstrapped fit

        Returns:
            dict(array): dictionary of arrays
        """
        feature_names_out = self.pipe[
            "ct"
        ].get_feature_names_out()  # somehow on pipe this does not work
        intercept, coefs = self.pipe["lr"].get_intercept_and_coefs()
        if self.bootstraps > 0:
            coefs = dict(zip(feature_names_out, coefs.T))
        else:
            coefs = dict(zip(feature_names_out, coefs))
        coefs["intercept"] = intercept
        return coefs

    def plot_predict_mean(
        self, df, time_feature, ax=None, data_kwargs=None, pred_kwargs=None
    ):
        """plot the prediction averaged over a datetime object. e.g. the hourly average Hb

        Args:
            df (pd.DataFrame): data
            time_feature (str): see https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#time-date-components. e.g.: 'hour'
            ax (matplotlib.axes, optional): axis to plot on if None create one. Defaults to None.
            data_kwargs (dict, optional): optional kwargs to plot data points
            pred_kwargs (dict, optional): optional kwargs to prediction line

        Returns:
            matplotlib.axes: axis
        """
        df[time_feature] = getattr(df[self.date_label].dt, time_feature)
        pred = self.predict(df)
        if self.bootstraps > 0:
            df["pred_mean"] = pred.mean(axis=0)
            df["pred_var"] = pred.var(axis=0)
        else:
            df["pred_mean"] = pred
            df["pred_var"] = 0

        t, Hb, pred_mean, pred_var = (
            df.groupby(time_feature)[["Hb", "pred_mean", "pred_var"]]
            .mean()
            .reset_index()
            .values.T
        )
        if ax is None:
            f, ax = plt.subplots(1)
        if data_kwargs is None:
            data_kwargs = dict(color="k", marker="o")
        if pred_kwargs is None:
            pred_kwargs = dict(color="C0")
        ax.plot(t, Hb, **data_kwargs)
        pl = ax.plot(t, pred_mean, **pred_kwargs)
        ax.fill_between(
            t,
            pred_mean - pred_var**0.5,
            pred_mean + pred_var**0.5,
            color=pl[0].get_color(),
            alpha=0.2,
        )
        return ax

    def plot_coefs(self, nsigma=2, significant_color="r", non_significant_color="b"):
        """Plot histogram of coefficients fitted in bootstraps

        Args:
            nsigma (int, optional): number of sigma that is considered significant. Defaults to 2.
            significant_color (str, optional): color. Defaults to "r".
            non_significant_color (str, optional): color. Defaults to "b".

        Raises:
            RuntimeError: if no bootstraps are done 

        Returns:
            mpl.axes: axis
        """
        if self.bootstraps == 0:
            raise RuntimeError("No bootstraps so cannot plot coefs")
        ncoefs = len(self.coefs)
        f, axes = plt.subplots(
            int(np.ceil(ncoefs / 4)), 4, figsize=(12, 4 * ncoefs / 4)
        )
        axes = axes.flatten()
        for key, ax in zip(self.coefs.keys(), axes):
            ax.set_title(key)
            mean = np.mean(self.coefs[key])
            std = np.std(self.coefs[key])
            if np.abs(mean / std) > nsigma:
                color = significant_color
            else:
                color = non_significant_color
            ax.hist(
                self.coefs[key],
                bins=20,
                density=True,
                label=f"{mean:.4f}+-{std:.4f}",
                color=color,
            )
            if key != "intercept":
                ax.axvline(0, ls=":", color="k")
            ax.legend()
        return axes


def get_amplitude_phase(k1, k2, period):
    # such that:
    # k1 + cos(2*pi*x/period) + k2 * sin(2*pi*x/period) = ampl*cos(2*pi*(x-phi)/period)
    # and the peak is at phase
    ampl = (k1**2 + k2**2) ** 0.5
    phase = np.arctan2(k2, k1) * period / (2 * np.pi)
    return ampl, phase


if __name__ == "__main__":

    # Usage:

    df = pd.read_parquet(
        "/mnt/c/Users/potha01m/data/processed_data/selected_columns_all_data.parquet",
        columns=[
            "KeyID",
            "Hb",
            "DonatieDateTime",
            "Donatiecentrumcode",
            "Geboortedatum",
            "Geslacht",
            "Donatiesoortcode",
            # "Donatie_Tijd_Start",
            # "Donatie_Tijd_Eind",
            # "RegistratieTijd",
        ],
        filters=[
            [
                ("DonatieDateTime", ">", pd.to_datetime("2007-01-01")),
                # ("DonatieDateTime", ">", pd.to_datetime("2010-01-01")),
                ("Donatiesoortcode", "==", "N"),
                # ('Donatiecentrumcode', 'not in', ['AD190', 'AD191', 'AD194']),
            ]
        ],
    )
    df["Hb"] = df["Hb"].mask((df["Hb"] < 4) | (df["Hb"] > 13))
    df["hour_since_midnight"] = (
        df["DonatieDateTime"] - df["DonatieDateTime"].dt.normalize()
    ) / pd.Timedelta("1 hour")
    df = df.query("~Hb.isna()")
    # df.drop('DonatieDateTime', axis=1, inplace=True)
    df = df.query(
        "hour_since_midnight > 8 & hour_since_midnight < 21 & Geslacht == 'F'"
    )  # .sample(10000)
    df['Age'] = np.round((df['DonatieDateTime'] - df['Geboortedatum']).dt.days/365.25, 0)

    pipe = TimeFeatureRegressionPipeline(
        ["hour", "hour", "month", "weekday", "year"],
        [24, 6, 12, 7], #NOTE: year does NOT get a period
        date_label="DonatieDateTime",
        y_label="Hb",
        bootstraps=10,
        covariate_labels=['Age']
    )
    pipe.fit(df)
    # print(pipe.coefs['intercept'])
    pipe.plot_predict_mean(df, "year")
    pipe.plot_coefs()
    plt.show()

