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
    sl_pct = max(0.35, min(float(np.percentile(adv_arr, 75)) * 1.05, 1.15))
    target_pct = max(sl_pct * 1.35, min(float(np.percentile(fav_arr, 40)), sl_pct * 1.85))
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
        'flip_countdown_str': time_msg,
        'flip_price_str': price_msg,
        'flip_pressure_pct': pressure
    }

def compute_prev_pressure(ohlc, hist_vecs, prev_ohlc, prev_vol, current_is_buy, block_len, future_len, sample_matches=15):
    p_vec = build_block_vectors(prev_ohlc[np.newaxis, :, :], prev_vol[np.newaxis, :])[0]
    p_dists = np.linalg.norm(hist_vecs - p_vec, axis=1)
    p_top = list()
    for s_i in np.argsort(p_dists):
        if all(abs(int(s_i) - ch) >= 12 for ch in p_top):
            p_top.append(int(s_i))
        if len(p_top) == sample_matches:
            break
    if len(p_top) < sample_matches:
        return 0
    p_chrono = sorted(p_top)[:10]
    p_up = float(np.mean([max(0.0, ((np.max(ohlc[i+block_len:i+block_len+future_len, 1]) - ohlc[i+block_len-1, 3]) / ohlc[i+block_len-1, 3]) * 100.0) for i in p_chrono]))
    p_dn = float(np.mean([max(0.0, ((ohlc[i+block_len-1, 3] - np.min(ohlc[i+block_len:i+block_len+future_len, 2])) / ohlc[i+block_len-1, 3]) * 100.0) for i in p_chrono]))
    tot = max(p_up + p_dn, 1e-8)
    minority = p_up if not current_is_buy else p_dn
    return min(99, max(5, int(round((minority / tot) * 180))))
def evaluate_nse_chakravyuh(results, rel_map, nifty_2h, vix_val, max_risk_inr=800.0):
    if not results or not rel_map:
        return {'has_trade': False, 'conclusion': "अभी कोई Nifty/Stock Option ब्रेकआउट सेटअप नहीं है — कोई ट्रेड न लें", 'setup_row': None, 'reversals': list()}
    pos_2h = [v['m2h'] for v in rel_map.values() if v['m2h'] > 0]
    neg_2h = [abs(v['m2h']) for v in rel_map.values() if v['m2h'] < 0]
    avg_pos_2h = float(np.mean(pos_2h)) if pos_2h else 0.0
    avg_neg_2h = float(np.mean(neg_2h)) if neg_2h else 0.0
    candidates = list()
    reversals = list()
    for r in results:
        tkr = r['ticker']
        if tkr not in rel_map:
            continue
        m = rel_map[tkr]
        fp = float(r['flip_pressure_pct'])
        prev_fp = float(r.get('prev_flip_pressure_pct', 0))
        vol_r = float(r.get('vol_ratio', 1.0))
        high_oos = (r['oos_wr'] >= 60.0)
        alpha_req = 0.50 if high_oos else 1.15

        ce_nifty_ok = (-0.35 <= nifty_2h <= 1.25)
        ce_alpha = (m['alpha'] >= alpha_req)
        ce_2h = (m['m2h'] > 0) and (avg_pos_2h > 0) and (m['m2h'] >= 1.4 * avg_pos_2h)
        ce_is_squeeze = (not r['is_buy']) and (55.0 <= fp <= 85.0) and (fp > prev_fp)
        ce_is_breakout = r['is_buy'] and (r['oos_wr'] >= 20.0) and (fp <= 70.0)
        ce_exh = (m['m1d'] <= 4.50)
        ce_vol = (vol_r >= 1.25)
        if ce_nifty_ok and ce_alpha and ce_2h and (ce_is_squeeze or ce_is_breakout) and ce_exh and ce_vol:
            mode_tag = "HIGH-OOS BREAKOUT" if (ce_is_breakout and high_oos) else ("BREAKOUT" if ce_is_breakout else "SHORT COVERING")
            score = abs(m['alpha']) + vol_r + (r['oos_wr'] / 35.0)
            candidates.append((score, "CE", mode_tag, r, m, vol_r))

        pe_nifty_ok = (-1.25 <= nifty_2h <= 0.35)
        pe_alpha = (m['alpha'] <= -alpha_req)
        pe_2h = (m['m2h'] < 0) and (avg_neg_2h > 0) and (abs(m['m2h']) >= 1.4 * avg_neg_2h)
        pe_is_squeeze = r['is_buy'] and (55.0 <= fp <= 85.0) and (fp > prev_fp)
        pe_is_breakdown = (not r['is_buy']) and (r['oos_wr'] >= 20.0) and (fp <= 70.0)
        pe_exh = (m['m1d'] >= -4.50)
        pe_vol = (vol_r >= 1.25)
        if pe_nifty_ok and pe_alpha and pe_2h and (pe_is_squeeze or pe_is_breakdown) and pe_exh and pe_vol:
            mode_tag = "HIGH-OOS BREAKDOWN" if (pe_is_breakdown and high_oos) else ("BREAKDOWN" if pe_is_breakdown else "LONG UNWINDING")
            score = abs(m['alpha']) + vol_r + (r['oos_wr'] / 35.0)
            candidates.append((score, "PE", mode_tag, r, m, vol_r))

        if fp > 90.0 and r.get('flip_candles', 999) <= 2:
            reversals.append(f"{r['clean_name']} (Pressure: {fp:.0f}%, {r['flip_countdown_str']}, {r['flip_price_str']})")

    if not candidates:
        return {
            'has_trade': False,
            'conclusion': f"अभी कोई सटीक Option Buying सेटअप नहीं है — कोई ट्रेड न लें (Nifty 2h: {nifty_2h:+.2f}% | India VIX: {vix_val:.2f})",
            'setup_row': None,
            'reversals': reversals
        }

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, opt_side, mode_tag, best_r, best_m, best_vol = candidates[0]
    ep = float(best_r['live_price'])
    atm_strike, step = get_atm_strike(ep)
    sl_pct = best_r['sl_pct']
    tp_pct = best_r['target_pct']

    if opt_side == "CE":
        strike_pick = f"{atm_strike} CE (ATM) या {atm_strike + step} CE (1-Step OTM)"
        spot_sl = ep * (1.0 - sl_pct / 100.0)
        spot_tp = ep * (1.0 + tp_pct / 100.0)
        dir_txt = f"BUY CALL (CE — {mode_tag})"
    else:
        strike_pick = f"{atm_strike} PE (ATM) या {atm_strike - step} PE (1-Step OTM)"
        spot_sl = ep * (1.0 + sl_pct / 100.0)
        spot_tp = ep * (1.0 - tp_pct / 100.0)
        dir_txt = f"BUY PUT (PE — {mode_tag})"

    # India VIX के अनुसार डायनेमिक प्रीमियम SL%
    prem_sl_pct = 20.0 if vix_val >= 18.0 else (15.0 if vix_val >= 14.0 else 12.0)
    net_risk_budget = max_risk_inr - 100.0
    max_buy_value = net_risk_budget / (prem_sl_pct / 100.0)
    sizing_txt = f"1 लिक्विड लॉट (कुल प्रीमियम खरीद ≤ ₹{max_buy_value:,.0f} रखें)"
    sl_txt = f"₹{spot_sl:,.2f} ({sl_pct:.2f}% | या प्रीमियम में {prem_sl_pct:.0f}% SL [VIX {vix_val:.1f}] = अधिकतम ₹{net_risk_budget:,.0f} लॉस + फीस ≤ ₹{max_risk_inr:,.0f})"

    setup_row = {
        'स्टॉक': best_r['clean_name'],
        'दिशा': dir_txt,
        'सुझावित स्ट्राइक (मासिक एक्सपायरी)': strike_pick,
        'स्पॉट एंट्री भाव': f"₹{ep:,.2f}",
        'सटीक पोज़िशन साइज़ (₹500–₹1k रिस्क)': sizing_txt,
        'सख्त Stop-Loss': sl_txt,
        'स्पॉट Take Profit': f"₹{spot_tp:,.2f} (+{tp_pct:.2f}%)"
    }
    return {
        'has_trade': True,
        'conclusion': f"{best_r['clean_name']} [{opt_side} | {mode_tag}] शर्तें पूरी कर रहा है (Alpha: {best_m['alpha']:+.2f}%, 2h: {best_m['m2h']:+.2f}%, Vol: {best_vol:.2f}x, OOS: {best_r['oos_wins']}/5)",
        'setup_row': setup_row,
        'reversals': reversals
    }

def analyze_nse_fno_blocks(block_len=50, future_len=12, sample_matches=15, max_risk_inr=800.0):
    is_open, session_msg = get_nse_session_status()
    all_tickers = NSE_FNO_STOCKS + BENCHMARK_TICKERS
    raw = yf.download(tickers=all_tickers, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
    nifty_df = raw["^NSEI"].dropna(subset=['Close']) if "^NSEI" in raw.columns.get_level_values(0) else pd.DataFrame()
    vix_df = raw["^INDIAVIX"].dropna(subset=['Close']) if "^INDIAVIX" in raw.columns.get_level_values(0) else pd.DataFrame()
    nifty_1d, nifty_2h = 0.0, 0.0
    if not nifty_df.empty:
        nifty_df.index = nifty_df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if nifty_df.index.tz is None else nifty_df.index.tz_convert('Asia/Kolkata')
        n_close = nifty_df['Close'].values
        n_prev = get_prev_day_close(nifty_df)
        nifty_1d = ((n_close[-1] - n_prev) / n_prev) * 100.0
        if len(n_close) >= 9:
            nifty_2h = ((n_close[-1] - n_close[-9]) / n_close[-9]) * 100.0
    vix_val = float(vix_df['Close'].iloc[-1]) if not vix_df.empty else 14.0
    results, rel_rows, rel_map = list(), list(), dict()
    for ticker in NSE_FNO_STOCKS:
        try:
            if ticker not in raw.columns.get_level_values(0):
                continue
            df = raw[ticker][['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            df[['Open', 'High', 'Low', 'Close']] = df[['Open', 'High', 'Low', 'Close']].ffill()
            df['Volume'] = df['Volume'].fillna(0)
            df = df.dropna(subset=['Close'])
            if len(df) < (block_len + future_len + 100):
                continue
            df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')
            ohlc, vol = df[['Open', 'High', 'Low', 'Close']].values, df['Volume'].values
            c_ohlc, c_vol, c_df = ohlc[-(block_len+1):-1], vol[-(block_len+1):-1], df.iloc[-(block_len+1):-1]
            c_vec = build_block_vectors(c_ohlc[np.newaxis, :, :], c_vol[np.newaxis, :])[0]
            h_lim = len(ohlc) - (block_len + future_len + 2)
            hist_vecs = build_block_vectors(
                sliding_window_view(ohlc[:h_lim+block_len], (block_len, 4))[:, 0, :, :],
                sliding_window_view(vol[:h_lim+block_len], block_len)
            )
            dists = np.linalg.norm(hist_vecs - c_vec, axis=1)
            top_o, top_d = list(), list()
            for s_i in np.argsort(dists):
                if all(abs(int(s_i) - ch) >= 12 for ch in top_o):
                    top_o.append(int(s_i))
                    top_d.append(s_i)
                if len(top_o) == sample_matches:
                    break
            if len(top_o) < sample_matches:
                continue
            ev = evaluate_stock_future(ohlc, df.index, top_o, block_len, future_len)
            flip_info = compute_flip_radar(ohlc, hist_vecs, c_ohlc, c_vol, ev['is_buy'], ev['avg_up'], ev['avg_dn'], block_len, future_len, sample_matches)
            prev_fp = compute_prev_pressure(ohlc, hist_vecs, ohlc[-(block_len+5):-5], vol[-(block_len+5):-5], ev['is_buy'], block_len, future_len, sample_matches)
            live_p = float(ohlc[-1, 3])
            p_1d = get_prev_day_close(df)
            p_2h = float(ohlc[-9, 3])
            m1d = ((live_p - p_1d) / p_1d) * 100.0
            m2h = ((live_p - p_2h) / p_2h) * 100.0
            alpha = m1d - nifty_1d
            vol_r = float(np.mean(c_vol[-8:]) / max(np.mean(c_vol[:-8]), 1e-8))
            clean_name = ticker.replace(".NS", "")
            role = "Leader" if alpha > 0.75 else ("Lagging" if alpha < -0.75 else "In-Line")
            rel_map[ticker] = {'m1d': m1d, 'm2h': m2h, 'alpha': alpha, 'role': role}
            rel_rows.append({
                'Stock': clean_name,
                'Live Price (₹)': f"₹{live_p:,.2f}",
                '1-Day Move': f"{m1d:+.2f}%",
                'Last 2h Move (8c)': f"{m2h:+.2f}%",
                'Vs Nifty (Alpha)': f"{alpha:+.2f}%",
                'Volume Surge': f"{vol_r:.2f}x",
                'Role': role
            })
            bo, bd = top_o[0], top_d[0]
            results.append({
                'ticker': ticker,
                'clean_name': clean_name,
                'live_price': live_p,
                'vol_ratio': vol_r,
                'similarity': max(0.0, (1.0 - (float(dists[bd])/14.0)) * 100.0),
                'curr_start': c_df.index[0].strftime('%d %b %H:%M'),
                'curr_end': c_df.index[-1].strftime('%d %b %H:%M'),
                'hist_start': df.index[bo].strftime('%d %b %H:%M'),
                'hist_end': df.index[bo+block_len-1].strftime('%d %b %H:%M'),
                'curr_df': c_df,
                'hist_df': df.iloc[bo:bo+block_len+future_len],
                'prev_flip_pressure_pct': prev_fp,
                **ev,
                **flip_info
            })
        except Exception:
            continue
    chakravyuh = evaluate_nse_chakravyuh(results, rel_map, nifty_2h, vix_val, max_risk_inr=max_risk_inr)
    meta = {
        'is_open': is_open,
        'session_msg': session_msg,
        'nifty_1d': nifty_1d,
        'nifty_2h': nifty_2h,
        'vix': vix_val,
        'chakravyuh': chakravyuh
    }
    return results, rel_rows, meta

