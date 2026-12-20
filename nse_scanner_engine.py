import yfinance as yf
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from datetime import datetime
import pytz
import warnings

warnings.filterwarnings('ignore')

NSE_FNO_STOCKS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "SBIN.NS", "BHARTIARTL.NS", "AXISBANK.NS", "LT.NS", "KOTAKBANK.NS",
    "M&M.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "SUNPHARMA.NS", "NTPC.NS",
    "TITAN.NS", "MARUTI.NS", "ADANIENT.NS", "TRENT.NS", "BEL.NS"
]

BENCHMARK_TICKERS = ["^NSEI", "^INDIAVIX"]

def get_nse_session_status():
    ist = pytz.timezone('Asia/Kolkata')
    now_ist = datetime.now(ist)
    wd = now_ist.weekday()
    mins = now_ist.hour * 60 + now_ist.minute
    if wd >= 5:
        return False, "बाज़ार बंद है (Weekend) — पिछले कारोबारी सत्र के डेटा पर विश्लेषण"
    if mins < (9 * 60 + 15):
        return False, "प्री-मार्केट समय — सुबह 9:45 AM के बाद ही लाइव सिग्नल लें"
    if mins < (9 * 60 + 45):
        return False, "⚠️ शुरुआती अस्थिरता (9:15–9:45 AM) — पहले 30 मिनट कोई नया ऑप्शन ट्रेड न लें"
    if mins >= (15 * 60 + 15):
        return False, "⚠️ इंट्राडे एग्ज़िट समय (3:15 PM के बाद) — कोई नई पोजीशन न बनाएं"
    return True, "✅ लाइव NSE ट्रेडिंग विंडो सक्रिय (9:45 AM – 3:15 PM IST)"

def get_atm_strike(spot_price):
    if spot_price < 500:
        step = 5
    elif spot_price < 1500:
        step = 10
    elif spot_price < 3500:
        step = 20
    elif spot_price < 10000:
        step = 50
    else:
        step = 100
    return int(round(spot_price / step) * step), step

def get_prev_day_close(df):
    dates = df.index.date
    last_date = dates[-1]
    prev_mask = dates < last_date
    if np.any(prev_mask):
        return float(df['Close'].values[prev_mask][-1])
    return float(df['Close'].iloc[max(0, len(df) - 26)])

def build_block_vectors(windows_ohlc, windows_vol):
    w_min = windows_ohlc.min(axis=(1, 2), keepdims=True)
    w_max = windows_ohlc.max(axis=(1, 2), keepdims=True)
    norm_ohlc = (windows_ohlc - w_min) / np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    v_mean = np.where(np.mean(windows_vol, axis=1, keepdims=True) == 0, 1e-8, np.mean(windows_vol, axis=1, keepdims=True))
    rel_vol = np.clip(windows_vol / v_mean, 0.0, 5.0)
    vol_adj_price = (norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]) * rel_vol * 1.5
    tp = (norm_ohlc[:, :, 1] + norm_ohlc[:, :, 2] + norm_ohlc[:, :, 3]) / 3.0
    cum_v = np.where(np.cumsum(rel_vol, axis=1) == 0, 1e-8, np.cumsum(rel_vol, axis=1))
    vwap_diff = (norm_ohlc[:, :, 3] - (np.cumsum(tp * rel_vol, axis=1) / cum_v)) * 1.2
    return np.hstack([norm_ohlc[:, :, 3], vol_adj_price, vwap_diff])

def evaluate_stock_future(ohlc_values, df_index, top_orig_indices, block_len, future_len):
    chrono = sorted(top_orig_indices)
    train_idx, oos_set = chrono[:10], set(chrono[10:])
    up_moves = [max(0.0, ((np.max(ohlc_values[i+block_len:i+block_len+future_len, 1]) - ohlc_values[i+block_len-1, 3]) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in train_idx]
    dn_moves = [max(0.0, ((ohlc_values[i+block_len-1, 3] - np.min(ohlc_values[i+block_len:i+block_len+future_len, 2])) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in train_idx]
    avg_up, avg_dn = float(np.mean(up_moves)), float(np.mean(dn_moves))
    is_buy = avg_up >= avg_dn
    adv_arr, fav_arr = (dn_moves, up_moves) if is_buy else (up_moves, dn_moves)
    sl_pct = max(0.35, min(float(np.percentile(adv_arr, 75)) * 1.05, 1.20))
    target_pct = max(sl_pct * 1.8, min(float(np.percentile(fav_arr, 45)), sl_pct * 2.5))
    total_wins, oos_wins, win_candles, matches_info = 0, 0, list(), list()
    for rank, o_idx in enumerate(top_orig_indices):
        ep = float(ohlc_values[o_idx + block_len - 1, 3])
        fut = ohlc_values[o_idx + block_len : o_idx + block_len + future_len]
        exp_ret = ((float(fut[-1, 3]) - ep) / ep) * 100.0
        sl_p = ep * (1 - sl_pct/100.0) if is_buy else ep * (1 + sl_pct/100.0)
        tp_p = ep * (1 + target_pct/100.0) if is_buy else ep * (1 - target_pct/100.0)
        is_win, out_txt, c_taken = False, "Session End", future_len
        for c_idx, c in enumerate(fut, start=1):
            h_sl = (is_buy and c[2] <= sl_p) or (not is_buy and c[1] >= sl_p)
            h_tp = (is_buy and c[1] >= tp_p) or (not is_buy and c[2] <= tp_p)
            if h_sl and h_tp:
                is_win = (c[3] >= c[0]) if is_buy else (c[3] < c[0])
                out_txt, c_taken = ("TP Hit (Same)" if is_win else "SL Hit (Same)"), c_idx
                break
            elif h_sl:
                is_win, out_txt, c_taken = False, "SL Hit", c_idx
                break
            elif h_tp:
                is_win, out_txt, c_taken = True, "TP Hit", c_idx
                break
        if is_win:
            total_wins += 1
            win_candles.append(c_taken)
            if o_idx in oos_set:
                oos_wins += 1
        m_fav = ((np.max(fut[:, 1]) - ep)/ep*100.0) if is_buy else ((ep - np.min(fut[:, 2]))/ep*100.0)
        m_adv = ((ep - np.min(fut[:, 2]))/ep*100.0) if is_buy else ((np.max(fut[:, 1]) - ep)/ep*100.0)
        matches_info.append({
            'Rank': f"#{rank+1:02d}",
            'Sample': "OOS (New 5)" if o_idx in oos_set else "Train (Old 10)",
            'Block End (IST)': df_index[o_idx+block_len-1].strftime('%d %b %H:%M'),
            'Result': f"{'WIN' if is_win else 'LOSS'} - {out_txt}",
            'Time': f"{c_taken}c ({c_taken*15}m)",
            'Max Fav': f"+{max(0.0, m_fav):.2f}%",
            'Max Adv': f"-{max(0.0, m_adv):.2f}%",
            'Session Move': f"{exp_ret:+.2f}%"
        })
    overall_wr = (total_wins / len(top_orig_indices)) * 100.0
    oos_wr = (oos_wins / len(oos_set)) * 100.0
    badge = "🔥 STRONG MOMENTUM" if (oos_wins >= 3 and overall_wr >= 50.0) else ("🟡 MODERATE" if oos_wins >= 2 else "⛔ WEAK / CHOPPY")
    return {
        'is_buy': is_buy, 'action_badge': badge,
        'direction': "BUY CE (Bullish)" if is_buy else "BUY PE (Bearish)",
        'overall_wr': overall_wr, 'oos_wr': oos_wr, 'total_wins': total_wins, 'oos_wins': oos_wins,
        'sl_pct': sl_pct, 'target_pct': target_pct, 'actual_rr': target_pct/sl_pct,
        'avg_up': avg_up, 'avg_dn': avg_dn, 'matches_info': matches_info
    }

def compute_flip_radar(ohlc, hist_vecs, c_ohlc, c_vol, current_is_buy, avg_up, avg_dn, block_len, future_len, sample_matches=15, max_lookahead=8):
    target_dir = "BUY CE" if not current_is_buy else "BUY PE"
    curr_dir = "CE" if current_is_buy else "PE"
    total_power = max(avg_up + avg_dn, 1e-8)
    minority_power = avg_up if not current_is_buy else avg_dn
    base_pressure = min(99, max(5, int(round((minority_power / total_power) * 180))))
    last_close = float(c_ohlc[-1, 3])
    last_vol = float(np.mean(c_vol[-4:]))
    flip_candles = None
    sim_ohlc = c_ohlc.copy()
    sim_vol = c_vol.copy()
    flat_candle = np.array([[last_close, last_close * 1.0003, last_close * 0.9997, last_close]])
    for step in range(1, max_lookahead + 1):
        sim_ohlc = np.vstack([sim_ohlc[1:], flat_candle])
        sim_vol = np.append(sim_vol[1:], last_vol)
        s_vec = build_block_vectors(sim_ohlc[np.newaxis, :, :], sim_vol[np.newaxis, :])[0]
        s_dists = np.linalg.norm(hist_vecs - s_vec, axis=1)
        s_top = list()
        for s_i in np.argsort(s_dists):
            if all(abs(int(s_i) - ch) >= 12 for ch in s_top):
                s_top.append(int(s_i))
            if len(s_top) == sample_matches:
                break
        if len(s_top) < sample_matches:
            continue
        s_chrono = sorted(s_top)[:10]
        s_up = float(np.mean([max(0.0, ((np.max(ohlc[i+block_len:i+block_len+future_len, 1]) - ohlc[i+block_len-1, 3]) / ohlc[i+block_len-1, 3]) * 100.0) for i in s_chrono]))
        s_dn = float(np.mean([max(0.0, ((ohlc[i+block_len-1, 3] - np.min(ohlc[i+block_len:i+block_len+future_len, 2])) / ohlc[i+block_len-1, 3]) * 100.0) for i in s_chrono]))
        if (s_up >= s_dn) != current_is_buy:
            flip_candles = step
            break
    instant_flip_price = None
    pct_steps = [0.25, 0.5, 0.8, 1.2, 1.8, 2.5] if not current_is_buy else [-0.25, -0.5, -0.8, -1.2, -1.8, -2.5]
    for pct in pct_steps:
        test_p = last_close * (1.0 + pct / 100.0)
        t_candle = np.array([[last_close, max(last_close, test_p), min(last_close, test_p), test_p]])
        t_ohlc = np.vstack([c_ohlc[1:], t_candle])
        t_vol = np.append(c_vol[1:], last_vol * 1.2)
        t_vec = build_block_vectors(t_ohlc[np.newaxis, :, :], t_vol[np.newaxis, :])[0]
        t_dists = np.linalg.norm(hist_vecs - t_vec, axis=1)
        t_top = list()
        for s_i in np.argsort(t_dists):
            if all(abs(int(s_i) - ch) >= 12 for ch in t_top):
                t_top.append(int(s_i))
            if len(t_top) == sample_matches:
                break
        if len(t_top) < sample_matches:
            continue
        t_chrono = sorted(t_top)[:10]
        t_up = float(np.mean([max(0.0, ((np.max(ohlc[i+block_len:i+block_len+future_len, 1]) - ohlc[i+block_len-1, 3]) / ohlc[i+block_len-1, 3]) * 100.0) for i in t_chrono]))
        t_dn = float(np.mean([max(0.0, ((ohlc[i+block_len-1, 3] - np.min(ohlc[i+block_len:i+block_len+future_len, 2])) / ohlc[i+block_len-1, 3]) * 100.0) for i in t_chrono]))
        if (t_up >= t_dn) != current_is_buy:
            instant_flip_price = test_p
            break
    if flip_candles is not None:
        f_mins = flip_candles * 15
        time_msg = f"{curr_dir} -> {target_dir} in ~{f_mins}m ({flip_candles}c)"
        pressure = max(base_pressure, min(98, int(round(100 - (flip_candles / max_lookahead) * 45))))
    else:
        time_msg = f"{curr_dir} Strong (>2h to Flip)"
        pressure = base_pressure
    price_msg = f"Instant {target_dir} at ₹{instant_flip_price:,.2f}" if instant_flip_price else "No Instant Flip within ±2.5%"
    return {
        'flip_candles': flip_candles if flip_candles is not None else 999,
