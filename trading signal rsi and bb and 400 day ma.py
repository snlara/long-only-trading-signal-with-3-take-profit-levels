import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def run_algo():
    while True:
        print("\n" + "="*45)
        symbol = input("Enter Stock Symbol (or 'exit' to quit): ").upper().strip()
        if symbol == 'EXIT':
            break
            
        choice = input("Enter 'd' (10Y Daily) or 'w' (20Y Weekly): ").lower().strip()
        
        if choice == 'd':
            interval, ma_period, chart_years, fetch_period = '1d', 400, 10, "13y"
        elif choice == 'w':
            interval, ma_period, chart_years, fetch_period = '1wk', 200, 20, "25y"
        else:
            print("Invalid input. Use 'd' or 'w'.")
            continue

        print(f"Fetching {fetch_period} of data for {symbol}...")
        
        try:
            df = yf.download(symbol, period=fetch_period, interval=interval, auto_adjust=True)
            if df.empty: continue
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)

            # --- Indicators ---
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            df['RSI'] = 100 - (100 / (1 + (gain / loss)))
            df['MA50'] = df['Close'].rolling(50).mean()
            df['BB_Lower'] = df['MA50'] - (2 * df['Close'].rolling(50).std())
            df['Long_MA'] = df['Close'].rolling(ma_period).mean()

            # Trim to requested window
            df = df.last(f'{chart_years}Y').copy()

            # --- CAGR Calculation for Moving Average ---
            # Formula: ((End / Start) ^ (1 / Years)) - 1
            ma_start = df['Long_MA'].dropna().iloc[0]
            ma_end = df['Long_MA'].dropna().iloc[-1]
            ma_cagr = ((ma_end / ma_start) ** (1 / chart_years)) - 1
            
            # --- Signal & Backtest Logic ---
            df['Base_Buy'] = (df['RSI'] < 30) & (df['Close'] <= df['BB_Lower']) & (df['Close'] < df['Long_MA'])
            sell_10, sell_20, sell_100 = [], [], []
            in_pos, qty, entry, t10, t20, t100 = False, 0, 0, 0, 0, 0

            for i in range(len(df)):
                row, dt = df.iloc[i], df.index[i]
                if not in_pos and row['Base_Buy']:
                    in_pos, qty, entry = True, 3, row['Close']
                    t10, t20, t100 = entry * 1.10, entry * 1.20, entry * 2.00
                elif in_pos:
                    if qty == 3 and row['High'] >= t10:
                        sell_10.append((dt, max(row['Open'], t10))); qty -= 1
                    elif qty == 2 and row['High'] >= t20:
                        sell_20.append((dt, max(row['Open'], t20))); qty -= 1
                    elif qty == 1 and row['High'] >= t100:
                        sell_100.append((dt, max(row['Open'], t100))); qty, in_pos = 0, False

            # --- Plotting ---
            fig, ax = plt.subplots(figsize=(15, 8))
            ax.plot(df.index, df['Close'], color='black', alpha=0.3, label='Price')
            ax.plot(df.index, df['Long_MA'], color='blue', linestyle='--', label=f'{ma_period} MA')
            
            # Scatter Signals
            buys = df[df['Base_Buy']]
            ax.scatter(buys.index, buys['Close'], color='limegreen', marker='^', s=120, label='BUY 3', zorder=5)
            
            for pts, c, m, lbl in [(sell_10, 'darkgreen', 'v', 'TP 10%'), 
                                   (sell_20, 'teal', 'v', 'TP 20%'), 
                                   (sell_100, 'gold', '*', 'TP 100%')]:
                if pts:
                    spd = pd.DataFrame(pts, columns=['d','p']).set_index('d')
                    ax.scatter(spd.index, spd['p'], color=c, marker=m, s=100 if m=='v' else 180, label=lbl, edgecolors='black' if m=='*' else 'none')

            # Stats Text Box
            stats_text = f"MA Period: {ma_period}\nChart Duration: {chart_years}Y\nMA CAGR: {ma_cagr:.2%}"
            props = dict(boxstyle='round', facecolor='white', alpha=0.8)
            ax.text(0.02, 0.95, stats_text, transform=ax.transAxes, verticalalignment='top', bbox=props, fontweight='bold')

            plt.title(f"{symbol} | {chart_years}Y Strategy | Trend CAGR: {ma_cagr:.2%}")
            plt.yscale('log')
            plt.legend(loc='lower left', ncol=2)
            plt.grid(True, which='both', alpha=0.2)
            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    run_algo()