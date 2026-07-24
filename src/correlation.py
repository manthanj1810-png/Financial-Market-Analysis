
import numpy as np
import pandas as pd


def compute_returns(price_df: pd.DataFrame) -> pd.DataFrame:
   
    return np.log(price_df / price_df.shift(1)).dropna()


def correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    
    return returns_df.corr()


def rolling_correlation(returns_df: pd.DataFrame, col_a: str, col_b: str, window: int = 60) -> pd.Series:
    
    return returns_df[col_a].rolling(window).corr(returns_df[col_b])


def macro_correlation(price_df: pd.DataFrame, macro_series: pd.Series, horizon: int = 60) -> pd.Series:
    
    combined = price_df.pct_change(horizon).join(macro_series.rename("macro")).dropna()
    return combined.corr()["macro"].drop("macro")
