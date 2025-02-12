import pandas as pd

def create_DonatieDateTime(df):
    date = pd.to_datetime(
        df["Donatiedatum"], format="%Y-%m-%d", errors="coerce"
    ).dt.date
    time = pd.to_datetime(
        df["Donatie_Tijd_Start"], format="%H:%M", errors="coerce"
    ).dt.time
    time = time.fillna("00:00:00")
    df["DonatieDateTime"] = pd.to_datetime(
        date.astype(str) + " " + time.astype(str), errors="coerce"
    )
    return df