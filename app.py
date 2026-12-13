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

def norm_win(w):
    w_min = w.min(axis=(1, 2), keepdims=True)
    w_max = w.max(axis=(1, 2), keepdims=True)
    denom = np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    n_ohlc = (w - w_min) / denom
    n_body = (n_ohlc[:, :, 3] - n_ohlc[:, :, 0]) * 1.5
    c_col = np.sign(w[:, :, 3] - w[:, :, 0]) * 0.4
    return np.hstack([n_ohlc.reshape(w.shape[0], -1), n_body, c_col])

def run_scanner():
    plen, fut_c, s_match = 6, 24, 5
    min_rng, req_wr = 0.60, 100.0

    with st.spinner("100 क्रिप्टो पेयर्स का लाइव डेटा स्कैन हो रहा है (15-20 सेकंड)..."):
        raw = yf.download(crypto_pairs, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
        best, max_ex = None, -1.0
        v_cnt, f_cnt, z_cnt, p_cnt = 0, 0, 0, 0

        for t in crypto_pairs:
            try:
                if t not in raw.columns.get_level_values(0): continue
                df = raw[t].dropna(subset=['Open', 'High', 'Low', 'Close']).copy()
                if len(df) < 250: continue
                df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')

                ohlc = df[['Open', 'High', 'Low', 'Close']].values
                c_ohlc = ohlc[-(plen + 1):-1]
                c_df = df.iloc[-(plen + 1):-1]
                c_hi, c_lo, c_cl = float(np.max(c_ohlc[:, 1])), float(np.min(c_ohlc[:, 2])), float(c_ohlc[-1, 3])
                if c_lo == 0 or c_hi == c_lo: continue

                rng_pct = ((c_hi - c_lo) / c_lo) * 100.0
                if rng_pct < min_rng or np.sum(np.abs(c_ohlc[:, 3] - c_ohlc[:, 0]) < (c_cl * 0.0002)) > 2:
                    f_cnt += 1; continue

                pos = (c_cl - c_lo) / (c_hi - c_lo)
                if 0.35 < pos < 0.65:
                    z_cnt += 1; continue

                is_buy = (pos <= 0.35)
                v_cnt += 1
                c_vec = norm_win(c_ohlc[np.newaxis, :, :])[0]

                h_lim = len(ohlc) - (plen + fut_c + 10)
                wins = sliding_window_view(ohlc[:h_lim + plen], (plen, 4))[:, 0, :, :]
                h_hi, h_lo, h_cl = np.max(wins[:, :, 1], axis=1), np.min(wins[:, :, 2], axis=1), wins[:, -1, 3]
                h_den = np.where((h_hi - h_lo) == 0, 1e-8, (h_hi - h_lo))
                h_rng = ((h_hi - h_lo) / np.where(h_lo == 0, 1e-8, h_lo)) * 100.0
                h_pos = (h_cl - h_lo) / h_den

                mask = (h_rng >= min_rng) & (h_pos <= 0.35 if is_buy else h_pos >= 0.65)
                if np.sum(mask) < s_match: continue

                v_map = np.where(mask)[0]
                dists = np.linalg.norm(norm_win(wins[mask]) - c_vec, axis=1)
                s_idx = np.argsort(dists)

                top = []
                for si in s_idx:
                    oi = int(v_map[si])
                    if all(abs(oi - ch) >= plen for ch in top): top.append(oi)
                    if len(top) == s_match: break
                if len(top) < s_match: continue

                bg, bd, sg, sd, minfo = [], [], [], [], []
                for rk, idx in enumerate(top):
                    mw = ohlc[idx:idx+plen]
                    mh, ml, mc = float(np.max(mw[:, 1])), float(np.min(mw[:, 2])), float(mw[-1, 3])
                    mz = ((mc - ml) / (mh - ml)) * 100.0 if mh > ml else 0.0
                    fut = ohlc[idx+plen:idx+plen+fut_c]
                    fh, fl = float(np.max(fut[:, 1])), float(np.min(fut[:, 2]))
                    b_g, b_d = ((fh - mc) / mc) * 100.0, ((mc - fl) / mc) * 100.0
                    s_g, s_d = ((mc - fl) / mc) * 100.0, ((fh - mc) / mc) * 100.0
                    bg.append(b_g); bd.append(b_d); sg.append(s_g); sd.append(s_d)
                    minfo.append({'rank': rk+1, 'start': df.index[idx].strftime('%d %b %Y %H:%M'), 'end': df.index[idx+plen-1].strftime('%d %b %Y %H:%M'), 'zone': mz, 'bg': b_g, 'bd': b_d, 'sg': s_g, 'sd': s_d})

                b_wr = (sum(1 for i in range(s_match) if bg[i] > bd[i]) / s_match) * 100.0
                s_wr = (sum(1 for i in range(s_match) if sg[i] > sd[i]) / s_match) * 100.0
                if (is_buy and b_wr < req_wr) or (not is_buy and s_wr < req_wr): continue

                p_cnt += 1
                ex = max(0.0, (1.0 - (float(dists[s_idx[0]]) / np.sqrt(plen*4 + plen*2.25 + plen*0.16))) * 100.0)
                if ex > max_ex:
                    max_ex = ex
                    best = {'t': t, 'cdf': c_df, 'hdf': df.iloc[top[0]:top[0]+plen+fut_c], 'ex': ex, 'zpos': pos*100.0, 'buy': is_buy,
                            'cs': c_df.index[0].strftime('%d %b %Y %H:%M'), 'ce': c_df.index[-1].strftime('%d %b %Y %H:%M'),
                            'hs': df.index[top[0]].strftime('%d %b %Y %H:%M'), 'he': df.index[top[0]+plen-1].strftime('%d %b %Y %H:%M'),
                            'cp': c_cl, 'abu': np.mean(bg), 'abd': np.mean(bd), 'asu': np.mean(sg), 'asd': np.mean(sd), 'minfo': minfo}
            except Exception:
                continue

        st.info(f"सक्रिय पेयर्स: {v_cnt} | फ्लैट हटाए: {f_cnt} | Mid-Zone हटाए: {z_cnt} | सभी शर्तें पास: {p_cnt}")

        if best:
            cp = best['cp']
            dec = 8 if cp < 0.01 else (4 if cp < 10 else 2)
            if best['buy']:
                side, wside = "BUY (LONG)", "SELL (SHORT)"
                ztxt = f"सपोर्ट ज़ोन के पास (नीचे से {best['zpos']:.1f}% पर)"
                sl_p = max(0.50, min(best['abd'] * 1.15, 2.5))
                tp_p, rr_p = best['abu'], sl_p * 3.5
                sl_pr, tp_pr, rr_pr = cp*(1-sl_p/100), cp*(1+tp_p/100), cp*(1+rr_p/100)
                rb = f"सभी 5/5 (100%) मैचों में बढ़त मिली (औसत +{best['abu']:.2f}%)"
                rw = f"SELL में औसत केवल +{best['asu']:.2f}% गिरावट मिली"
            else:
                side, wside = "SELL (SHORT)", "BUY (LONG)"
                ztxt = f"रेजिस्टेंस ज़ोन के पास (ऊपर {best['zpos']:.1f}% पर)"
                sl_p = max(0.50, min(best['asd'] * 1.15, 2.5))
                tp_p, rr_p = best['asu'], sl_p * 3.5
                sl_pr, tp_pr, rr_pr = cp*(1+sl_p/100), cp*(1-tp_p/100), cp*(1-rr_p/100)
                rb = f"सभी 5/5 (100%) मैचों में गिरावट मिली (औसत +{best['asu']:.2f}%)"
                rw = f"BUY में औसत केवल +{best['abu']:.2f}% बढ़त मिली"

            st.success(f"### 🏆 सर्वश्रेष्ठ पैटर्न: **{best['t']}** (सटीकता: {best['ex']:.2f}%)")
            st.write(f"**📍 ज़ोन:** {ztxt} | **📅 वर्तमान (IST):** {best['cs']} से {best['ce']} | **🔍 #1 मैच:** {best['hs']} से {best['he']}")
            c1, c2 = st.columns(2)
            c1.markdown(f"#### ✅ बेहतर साइड: `{side}`\n{rb}")
            c2.markdown(f"#### ❌ खराब साइड: `{wside}`\n{rw}")

            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("दिशा (Action)", side)
            m2.metric("एंट्री (Entry)", f"${cp:.{dec}f}")
            m3.metric(f"स्टॉप-लॉस ({sl_p:.2f}%)", f"${sl_pr:.{dec}f}")
            m4.metric(f"1:3.5 टारगेट ({rr_p:.2f}%)", f"${rr_pr:.{dec}f}")
            st.write(f"**24-कैंडल औसत टारगेट:** `${tp_pr:.{dec}f}` (औसत लाभ: {tp_p:.2f}%)")

            st.markdown("### 📋 पिछले सभी 5/5 (100% सफल) मैचों का विवरण")
            tdata = [{"मैच #": m['rank'], "शुरुआत": m['start'], "अंत": m['end'], "ज़ोन": f"{m['zone']:.1f}%",
                      "लाभ": f"+{m['bg'] if best['buy'] else m['sg']:.2f}%",
                      "गिरावट/DD": f"-{m['bd'] if best['buy'] else m['sd']:.2f}%"} for m in best['minfo']]
            st.table(pd.DataFrame(tdata))

            fig, ax = plt.subplots(1, 2, figsize=(15, 5))
            mpf.plot(best['cdf'], type='candle', style='charles', ax=ax[0], warn_too_much_data=1000)
            ax[0].set_title(f"{best['t']} - Current 6 Candles (15m)")
            mpf.plot(best['hdf'], type='candle', style='charles', ax=ax[1], warn_too_much_data=1000)
            ax[1].axvline(x=plen-0.5, color='blue', linestyle='--')
            ax[1].set_title(f"{best['t']} - #1 Match ({best['ex']:.2f}%)")
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.error("❌ अभी कोई क्रिप्टो पेयर 100% (5/5) और सख्त ज़ोन की शर्त पूरी नहीं कर रहा है।")

if st.button("🔄 दोबारा लाइव स्कैन करें"):
    run_scanner()
else:
    run_scanner()
