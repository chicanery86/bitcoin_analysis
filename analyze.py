import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from utils import calculate_moving_average, calculate_volatility

def fetch_bitcoin_data():
    btc = yf.Ticker("BTC-USD")
    df = btc.history(period="max")
    return df

def analyze_price_trends(df):
    df['MA_50'] = calculate_moving_average(df['Close'], 50)
    df['MA_200'] = calculate_moving_average(df['Close'], 200)
    return df

def plot_results(df):
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Close'], label='BTC Price')
    plt.plot(df.index, df['MA_50'], label='50-day MA')
    plt.plot(df.index, df['MA_200'], label='200-day MA')
    plt.title('Bitcoin Price Analysis')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.savefig('data/bitcoin_analysis.png')
    plt.show()

if __name__ == "__main__":
    df = fetch_bitcoin_data()
    df = analyze_price_trends(df)
    volatility = calculate_volatility(df['Close'])
    print(f"Current Bitcoin Volatility: {volatility:.4f}")
    plot_results(df)
    df.to_csv('data/bitcoin_data.csv')
    print("Analysis complete. Results saved to data/ directory.")
