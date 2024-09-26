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
    return np.cos(2*np.pi*x/period)
def sin_func(x, period=24):
    return np.sin(2*np.pi*x/period)


class TimeFeaturesExtractor(BaseEstimator, TransformerMixin):
    """extract features from datetime in pandas dataframe"""
    def __init__(self, key, features_to_extract=['hour']):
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
        X = X.copy() #need to copy here
        dt = X[self.key]
        self.feature_names_in_ = X.columns
        for feat in self.features_to_extract:
            if feat == 'hour_continuous':
                # take the hour with decimals, this can be nice for plotting
                X.loc[:, feat] = (dt - dt.dt.normalize()) / pd.Timedelta("1 hour")
                #TODO: continuous for hour is possible, but what about month/year etc.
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
            X.loc[:, f'cos_{feat}_{period}'] = cos_func(X[feat], period)
            X.loc[:, f'sin_{feat}_{period}'] = sin_func(X[feat], period)
            
        X.drop(self.features, axis=1, inplace=True)
        return X
    
    def get_feature_names_out(self, input_features=None):
        features = []
        for feat, period in zip(self.features, self.periods):
            features.append(f'cos_{feat}')
            features.append(f'sin_{feat}')
        return features

class BootstrapLinearRegression(BaseEstimator, TransformerMixin):
    def __init__(self, nboot=10):
        self.lr = LinearRegression()
        self.nboot = nboot
        self.lr_list = []
 
    def fit(self, X, y):
        if self.nboot > 0:
            for i in tqdm(range(self.nboot)):
                lr = LinearRegression()
                X_, y_ = resample(X, y)
                lr.fit(X_, y_)
                self.lr_list.append(lr)
            
        self.lr.fit(X, y) #on full dataset
                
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

def create_pipe(time_features, periods, date_label, covariate_labels=None, scale_covariates=True, bootstraps=0):
    if covariate_labels is None:
        covariate_labels = []
    trig_features = time_features.copy()
    if 'year' in trig_features:
        trig_features.remove('year')
        covariate_labels += ['year']
    if scale_covariates:
        scaler = StandardScaler()
    else:
        scaler = FunctionTransformer(lambda x: x)
    pipe = Pipeline([
        ('time_feats', TimeFeaturesExtractor(key=date_label, features_to_extract=time_features)),
        ('trig_feats', TrigTimeFeatureExtractor(trig_features, periods)),
        ('ct', ColumnTransformer([('scaler', scaler, covariate_labels)], remainder='passthrough', force_int_remainder_cols=False, verbose_feature_names_out=False)),
        ('lr', BootstrapLinearRegression(nboot=bootstraps))
    ])
    return pipe

def create_X_y(df, date_label, ylabel, covariate_labels=None):
    if covariate_labels is None:
        covariate_labels = []
    X_labels = [date_label] + covariate_labels
    X = df[X_labels]
    try:
        y = df[ylabel]
    except KeyError:
        y = None
    return X, y

def fit(pipe, df, date_label, ylabel, covariate_labels=None):
    X, y = create_X_y(df, date_label=date_label, ylabel=ylabel, covariate_labels=covariate_labels)
    pipe.fit(X, y)
    
def predict(pipe, df, date_label, covariate_labels=None):
    X, _ = create_X_y(df, date_label=date_label, ylabel='pass', covariate_labels=covariate_labels)
    return pipe.predict(X)

def get_coefs(pipe):
    feature_names_out = pipe['ct'].get_feature_names_out() #somehow on pipe this does not work
    intercept, coefs = pipe['lr'].get_intercept_and_coefs()
    if pipe['lr'].nboot > 0:
        coefs = dict(zip(feature_names_out, coefs.T))
    else:
        coefs = dict(zip(feature_names_out, coefs))
    coefs['intercept'] = intercept
    return coefs

def plot_predict_hour(df, pipe, ax=None, data_kwargs=None, pred_kwargs=None):
    """Plot hourly prediction, by default with 1sigma interval if bootstraps available"""
    # df['hour'] = df['DonatieDateTime'].dt.hour
    dx = 0.5
    df['hour'] = (np.round(df['hour_since_midnight']/dx)*dx)
        
    pred = predict(pipe, df)
    if pipe['lr'].nboot > 0:
        pred_mean = pred.mean(axis=0)
        pred_var = pred.var(axis=0)
    else:
        pred_mean = pred
        pred_var = 0
    df['pred_mean'] = pred_mean
    df['pred_var'] = pred_var
    t, Hb, pred_mean, pred_var = df.groupby('hour')[['Hb', 'pred_mean', 'pred_var']].mean().reset_index().values.T
    if ax is None:
        f, ax = plt.subplots(1)
    if data_kwargs is None:
        data_kwargs = dict(color='k', marker='o')
    if pred_kwargs is None:
        pred_kwargs = dict(color='C0')
    ax.plot(t, Hb, **data_kwargs)
    pl = ax.plot(t, pred_mean, **pred_kwargs)
    ax.fill_between(t, pred_mean-pred_var**0.5, pred_mean+pred_var**0.5, color=pl[0].get_color(), alpha=0.2)

def plot_coefs(coefs, nsigma=2, significant_color='r', non_significant_color='b'):
    f, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()
    for key, ax in zip(coefs.keys(), axes):
        ax.set_title(key)
        mean = np.mean(coefs[key])
        std = np.std(coefs[key])
        if np.abs(mean/std) > nsigma:
            color = significant_color
        else:
            color = non_significant_color
        ax.hist(coefs[key], bins=20, density=True, label=f"{mean:.4f}+-{std:.4f}", color=color)
        
        ax.axvline(0, ls=':', color='k')
        ax.legend()
        
        
def get_amplitude_phase(k1, k2, period):
    #such that: 
    # k1 + cos(2*pi*x/period) + k2 * sin(2*pi*x/period) = ampl*cos(2*pi*(x-phi)/period)
    # and the peak is at phase
    ampl = (k1**2 + k2**2)**0.5
    phase = np.arctan2(k2, k1)*period/(2*np.pi)
    return ampl, phase

# if __name__ == '__main__':
   
    #Usage:
    
    # df = pd.read_parquet(
    #     "/mnt/c/Users/potha01m/data/processed_data/selected_columns_all_data.parquet",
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
    #             ('DonatieDateTime', '>', pd.to_datetime('2007-01-01')),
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
    # df = df.query("hour_since_midnight > 8 & hour_since_midnight < 21 & Geslacht == 'F'").sample(10000)
     
    # nboot =  0 # number of bootstraps
    # period = 24
    # # Can also add more time features like year, weekday
    # df['starttime'] = df['DonatieDateTime']
    # pipe = create_pipe(['hour'], [period], date_label='starttime', bootstraps=nboot)
    # fit(pipe, df, date_label='starttime')
    
    #plot and inspect, work in progress
    # plot_predict_hour(df, pipe)
    # coefs = get_coefs(pipe)
    # print(coefs)
    # # plot_coefs(coefs)
    # ampl, phase = get_amplitude_phase(coefs['cos_hour_continuous_24'], coefs['sin_hour_continuous_24'])
    # print(ampl, phase)
    # # plt.show()
    # print(coefs)