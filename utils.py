import numpy as np

def calculate_moving_average(data, window):
    return data.rolling(window=window).mean()

def calculate_volatility(data):
    returns = data.pct_change().dropna()
    return np.std(returns) * np.sqrt(252)

def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))
