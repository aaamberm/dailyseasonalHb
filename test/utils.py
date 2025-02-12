import numpy as np
import pandas as pd


def load_data():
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
                ('DonatieDateTime', '>', pd.to_datetime('2007-01-01')),
                # ("DonatieDateTime", ">", pd.to_datetime("2010-01-01")),
                ("Donatiesoortcode", "==", "N"),
                # ('Donatiecentrumcode', 'not in', ['AD190', 'AD191', 'AD194']),
            ]
        ],
    )

    # df = df[df["Donatiesoortcode"].eq("N").groupby(df["KeyID"]).transform("any")]
    df['nth_don'] = df.groupby('KeyID').cumcount()
    # df = df.query('nth_don == 0')
    # df = df.query('Donatiecentrumcode == "RT350"')
    # df.drop('nth_don', axis=1, inplace=True)
    df["Hb"] = df["Hb"].mask((df["Hb"] < 4) | (df["Hb"] > 13))
    df["hour_since_midnight"] = (
        df["DonatieDateTime"] - df["DonatieDateTime"].dt.normalize()
    ) / pd.Timedelta("1 hour")
    df["min_since_midnight"] = (
        df["DonatieDateTime"] - df["DonatieDateTime"].dt.normalize()
    ) / pd.Timedelta("1 min")
    df = df.query("~Hb.isna()")
    # df.drop('DonatieDateTime', axis=1, inplace=True)
    df = df.query("hour_since_midnight > 8 & hour_since_midnight < 21")
    return df


def profile_1d(
    x,
    y,
    bins,
    stat="mean",
    weights=None,
    remove_outliers=(-np.inf, np.inf),
    bootstraps=0,
):
    """profile_1d.

    Parameters
    ----------
    x : array like
        array of values on x axis to bin
    y : array like
        array of values to apply stat on every bin
    bins :
        bins
    stat :
        stat
    remove_outliers :
        remove_outliers
    bootstraps :
        bootstraps
    """
    if isinstance(bins, int):
        nb = bins
        bins = np.linspace(x.min(), x.max(), nb)
    nb = len(bins) - 1
    mb = (bins[1:] + bins[:-1]) / 2
    xs = np.zeros(nb)
    ys = np.zeros(nb)
    yerr = np.zeros(nb)
    ns = np.zeros(nb)
    mask = (y > remove_outliers[0]) & (y < remove_outliers[1])
    y = y[mask]
    x = x[mask]
    for i in range(nb):
        mask = (x >= bins[i]) & (x < bins[i + 1])
        _x = x[mask]
        _y = y[mask]
        n = len(_y)
        if n <= 1:
            mu, std = np.nan, np.nan
        else:
            if stat == "mean":
                if bootstraps > 0:
                    if weights is None:
                        mu, std = bootstrap_func_mean_std(_y, stat, bootstraps)
                    else:
                        raise NotImplementedError(
                            "if weighted bootstraps does not work"
                        )
                else:
                    if weights is None:
                        mu = np.mean(_y)
                        std = np.std(_y) / np.sqrt(n)
                    else:
                        mu = np.average(_y, weights=weights[mask])
                        std = np.sqrt(
                            np.average((_y - mu) ** 2, weights=weights[mask]) / n
                        )
            else:
                if bootstraps > 0:
                    mu, std = bootstrap_func_mean_std(_y, lambda x: stat(x), bootstraps)
                else:
                    mu = stat(_y)
                    std = 0
                    raise UserWarning("No uncertainty on points, set bootstraps > 0")

        xs[i] = np.mean(_x)
        ys[i] = mu
        yerr[i] = std
        ns[i] = n

    return xs, ys, yerr, ns


def bootstrap_func(y, stat=lambda x: np.mean(x), n_boot=100):
    if stat == "mean":
        func = lambda x: np.mean(x)
    elif stat == "median":
        func = lambda x: np.median(x)
    elif stat == "std":
        func = lambda x: np.std(x)
    elif isinstance(stat, (int, float)):
        func = lambda x: np.percentile(x, stat)
    elif callable(stat):
        func = stat
    else:
        print(stat)
        raise NotImplementedError("stat argument was not correct")
    n = len(y)
    boot_stat = []
    for i in range(n_boot):
        randints = np.random.randint(0, n, n)
        boot_stat.append(func(y.take(randints)))
    return boot_stat


def bootstrap_func_mean_std(y, stat=lambda x: np.mean(x), n_boot=100):
    boots = bootstrap_func(y, stat, n_boot)
    return np.mean(boots), np.std(boots)
