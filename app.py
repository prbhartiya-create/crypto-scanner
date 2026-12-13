import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Crypto Pattern Scanner", layout="wide")
st.title("🏆 प्रीमियम ज़ोन + 100% सफलता दर (5/5) क्रिप्टो स्कैनर")

crypto_pairs = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
    "ADA-USD", "DOGE-USD", "AVAX-USD", "TRX-USD", "DOT-USD",
    "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD",
    "NEAR-USD", "UNI7083-USD", "APT21794-USD", "ICP-USD", "ETC-USD",
    "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD",
    "ARB11841-USD", "OP-USD", "INJ-USD", "IMX10603-USD", "RENDER-USD",
    "GRT6719-USD", "AAVE-USD", "ALGO-USD", "FTM-USD", "THETA-USD",
    "SUI20947-USD", "SEI-USD", "TIA22861-USD", "FET-USD", "PEPE24478-USD",
    "GALA-USD", "SAND-USD", "MANA-USD", "AXS-USD", "CHZ-USD",
    "CRV-USD", "SNX-USD", "COMP5692-USD", "MKR-USD", "LDO-USD",
    "RUNE-USD", "DYDX-USD", "ENS-USD", "EGLD-USD", "FLOW-USD",
    "KAVA-USD", "ZIL-USD", "BAT-USD", "1INCH-USD", "ANKR-USD",
    "ROSE-USD", "CELO-USD", "SKL-USD", "UMA-USD", "BAND-USD",
    "SUSHI-USD", "KNC-USD", "CTSI-USD", "SPELL-USD", "ILV-USD",
    "QTUM-USD", "GLM-USD", "KSM-USD", "ONT-USD", "ZRX-USD",
    "ENJ-USD", "STORJ-USD", "ICX-USD", "OMG-USD", "SC-USD",
    "ZEC-USD", "DASH-USD", "NEO-USD", "IOTA-USD", "XTZ-USD",
    "EOS-USD", "WAVES-USD", "RVN-USD", "DGB-USD", "HOT2682-USD",
    "IOST-USD", "CELR-USD", "COTI-USD", "LRC-USD", "YFI-USD",
    "BAL-USD", "ZEN-USD", "ONE3945-USD", "HNT-USD", "MINA-USD"
]

def normalize_ohlc_windows(windows_ohlc):
    w_min = windows_ohlc.min(axis=(1, 2), keepdims=True)
    w_max = windows_ohlc.max(axis=(1, 2), keepdims=True)
    denom = np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    norm_ohlc = (windows_ohlc - w_min) / denom
    norm_body = (norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]) * 1.5
    candle_color = np.sign(windows_ohlc[:, :, 3] - windows_ohlc[:, :, 0]) * 0.4
    flat_ohlc = norm_ohlc.reshape(windows_ohlc.shape[0], -1)
    return np.hstack([flat_ohlc, norm_body, candle_color])

def run_scanner():
    interval = "15m"
    period = "60d"
    pattern_length = 6
    future_candles = pattern_length * 4
    sample_matches = 5
    min_range_pct = 0.60
    required_win_rate = 100.0

    with st.spinner("सभी 100 क्रिप्टो पेयर्स का लाइव डेटा डाउनलोड और स्कैन हो रहा है... कृपया 15-20 सेकंड प्रतीक्षा करें।"):
        raw_data = yf.download(
            tickers=crypto_pairs,
            period=period,
            interval=interval,
            group_by='ticker',
            threads=True,
            progress=False,
            auto_adjust=True
        )

        best_overall = None
        highest_exactness = -1.0
        valid_pairs_count = 0
        skipped_flat_count = 0
        skipped_bad_zone_count = 0
        passed_all_filters_count = 0

        for ticker in crypto_pairs:
            try:
                if ticker not in raw_data.columns.get_level_values(0):
                    continue
                df = raw_data[ticker].copy()
                df.dropna(subset=['Open', 'High', 'Low', 'Close'], inplace=True)
                if len(df) < 250:
                    continue

                if df.index.tz is None:
                    df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
                else:
                    df.index = df.index.tz_convert('Asia/Kolkata')

                ohlc_values = df[['Open', 'High', 'Low', 'Close']].values
                current_ohlc = ohlc_values[-(pattern_length + 1):-1]
                current_df = df.iloc[-(pattern_length + 1):-1]

                c_high = float(np.max(current_ohlc[:, 1]))
                c_low = float(np.min(current_ohlc[:, 2]))
                c_close = float(current_ohlc[-1, 3])
                if c_low == 0 or c_high == c_low:
                    continue
                range_pct = ((c_high - c_low) / c_low) * 100.0
                flat_candles = np.sum(np.abs(current_ohlc[:, 3] - current_ohlc[:, 0]) < (c_close * 0.0002))
                if range_pct < min_range_pct or flat_candles > 2:
                    skipped_flat_count += 1
                    continue

                price_pos_in_range = (c_close - c_low) / (c_high - c_low)
                if 0.35 < price_pos_in_range < 0.65:
                    skipped_bad_zone_count += 1
                    continue

                is_current_buy_zone = (price_pos_in_range <= 0.35)
                valid_pairs_count += 1
                current_vec = normalize_ohlc_windows(current_ohlc[np.newaxis, :, :])[0]

                hist_limit = len(ohlc_values) - (pattern_length + future_candles + 10)
                all_windows = sliding_window_view(
                    ohlc_values[:hist_limit + pattern_length],
                    window_shape=(pattern_length, 4)
                )[:, 0, :, :]

                h_highs = np.max(all_windows[:, :, 1], axis=1)
                h_lows = np.min(all_windows[:, :, 2], axis=1)
                h_closes = all_windows[:, -1, 3]
                h_denom = np.where((h_highs - h_lows) == 0, 1e-8, (h_highs - h_lows))
                h_ranges = ((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0
                h_zone_pos = (h_closes - h_lows) / h_denom

                if is_current_buy_zone:
                    valid_hist_mask = (h_ranges >= min_range_pct) & (h_zone_pos <= 0.35)
                else:
                    valid_hist_mask = (h_ranges >= min_range_pct) & (h_zone_pos >= 0.65)

                if np.sum(valid_hist_mask) < sample_matches:
                    continue

                valid_indices_map = np.where(valid_hist_mask)[0]
                filtered_windows = all_windows[valid_hist_mask]
                all_vecs = normalize_ohlc_windows(filtered_windows)
                distances = np.linalg.norm(all_vecs - current_vec, axis=1)
                sorted_sub_indices = np.argsort(distances)

                top_indices = []
                for sub_idx in sorted_sub_indices:
                    orig_idx = int(valid_indices_map[sub_idx])
                    if all(abs(orig_idx - chosen) >= pattern_length for chosen in top_indices):
                        top_indices.append(orig_idx)
                    if len(top_indices) == sample_matches:
                        break

                if len(top_indices) < sample_matches:
                    continue

                buy_gains, sell_gains = [], []
                buy_drawdowns, sell_drawdowns = [], []
                matches_info = []

                for rank, idx in enumerate(top_indices):
                    m_window = ohlc_values[idx : idx + pattern_length]
                    m_high = float(np.max(m_window[:, 1]))
                    m_low = float(np.min(m_window[:, 2]))
                    m_close = float(m_window[-1, 3])
                    m_zone = ((m_close - m_low) / (m_high - m_low)) * 100.0 if m_high > m_low else 0.0

                    entry_p = m_close
                    fut = ohlc_values[idx + pattern_length : idx + pattern_length + future_candles]
                    max_h = float(np.max(fut[:, 1]))
                    min_l = float(np.min(fut[:, 2]))

                    b_gain = ((max_h - entry_p) / entry_p) * 100.0
                    b_dd = ((entry_p - min_l) / entry_p) * 100.0
                    s_gain = ((entry_p - min_l) / entry_p) * 100.0
                    s_dd = ((max_h - entry_p) / entry_p) * 100.0

                    buy_gains.append(b_gain)
                    buy_drawdowns.append(b_dd)
                    sell_gains.append(s_gain)
                    sell_drawdowns.append(s_dd)

                    matches_info.append({
                        'rank': rank + 1,
                        'start': df.index[idx].strftime('%d %b %Y %H:%M'),
                        'end': df.index[idx + pattern_length - 1].strftime('%d %b %Y %H:%M'),
                        'zone_pos': m_zone,
                        'buy_gain': b_gain,
                        'buy_dd': b_dd,
                        'sell_gain': s_gain,
                        'sell_dd': s_dd
                    })

                buy_wins = sum(1 for i in range(sample_matches) if buy_gains[i] > buy_drawdowns[i])
                sell_wins = sum(1 for i in range(sample_matches) if sell_gains[i] > sell_drawdowns[i])
                buy_wr = (buy_wins / sample_matches) * 100.0
                sell_wr = (sell_wins / sample_matches) * 100.0

                if is_current_buy_zone and buy_wr < required_win_rate:
                    continue
                if (not is_current_buy_zone) and sell_wr < required_win_rate:
                    continue

                passed_all_filters_count += 1
                best_idx = top_indices[0]
                best_dist = float(distances[sorted_sub_indices[0]])
                max_possible_dist = np.sqrt(pattern_length * 4 + pattern_length * (1.5**2) + pattern_length * (0.4**2))
                exactness_pct = max(0.0, (1.0 - (best_dist / max_possible_dist)) * 100.0)

                if exactness_pct > highest_exactness:
                    highest_exactness = exactness_pct
                    best_overall = {
                        'ticker': ticker,
                        'current_df': current_df,
                        'hist_df': df.iloc[best_idx : best_idx + pattern_length + future_candles],
                        'exactness': exactness_pct,
                        'range_pct': range_pct,
                        'zone_pos': price_pos_in_range * 100.0,
                        'is_buy_zone': is_current_buy_zone,
                        'curr_start': current_df.index[0].strftime('%d %b %Y %H:%M'),
                        'curr_end': current_df.index[-1].strftime('%d %b %Y %H:%M'),
