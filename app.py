import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from datetime import datetime
import pytz
from nse_scanner_engine import analyze_nse_fno_blocks

st.set_page_config(page_title="NSE F&O Stock Option Buying Scanner (Top 20)", layout="wide")
st.title("🇮🇳 Nifty 50 & Top-20 F&O Stocks — Option Buying & Short Covering Scanner")

c_ctrl1, c_ctrl2 = st.columns([1.2, 2.8])
with c_ctrl1:
    max_risk_inr = st.slider(
        "प्रति ट्रेड अधिकतम रिस्क बजट (₹):",
        min_value=500,
        max_value=1000,
        value=800,
        step=50
    )
with c_ctrl2:
    st.write("")
    run_scan = st.button(
        f"Analyze Top 20 NSE F&O Stocks (Max Risk: ₹{max_risk_inr} | 15m Intraday)",
        type="primary",
        use_container_width=True
    )

if run_scan:
    with st.spinner("सभी 20 NSE F&O स्टॉक्स, Nifty 50 Alpha और India VIX का विश्लेषण हो रहा है..."):
        res_list, rel_rows, meta = analyze_nse_fno_blocks(max_risk_inr=float(max_risk_inr))
        st.session_state['nse_res'] = res_list
        st.session_state['nse_rel'] = rel_rows
        st.session_state['nse_meta'] = meta
        st.session_state['nse_risk'] = max_risk_inr
        ist = pytz.timezone('Asia/Kolkata')
        st.session_state['nse_time'] = datetime.now(ist).strftime("%d %b %Y %H:%M IST")

res_list = st.session_state.get('nse_res', None)
rel_rows = st.session_state.get('nse_rel', None)
meta = st.session_state.get('nse_meta', None)
scan_time = st.session_state.get('nse_time', "")
saved_risk = st.session_state.get('nse_risk', max_risk_inr)

if res_list is not None and meta is not None:
    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    c_m1.metric("Nifty 50 (1-Day)", f"{meta['nifty_1d']:+.2f}%", f"2h: {meta['nifty_2h']:+.2f}%")
    c_m2.metric("India VIX", f"{meta['vix']:.2f}", "Safe < 18" if meta['vix'] < 18 else "High Volatility")
    c_m3.metric("स्कैन समय", scan_time)
    c_m4.info(meta['session_msg'])

    cv = meta['chakravyuh']
    st.markdown("---")
    st.header(f"🎯 चक्रव्यूह मोड — NSE Option Buying & Short Covering Radar (Max Risk: ₹{saved_risk})")
    if not cv['has_trade']:
        st.error(f"### 1. एकमात्र निष्कर्ष: {cv['conclusion']}")
        st.write("**2. सीधा ट्रेड सेटअप तालिका:** अभी सभी शर्तें एक साथ पूरी न होने के कारण कोई Option Buying सेटअप सक्रिय नहीं है।")
    else:
        st.success(f"### 1. एकमात्र निष्कर्ष: {cv['conclusion']}")
        st.write("**2. सीधा Option Buying ट्रेड सेटअप तालिका:**")
        st.dataframe(pd.DataFrame([cv['setup_row']]), use_container_width=True, hide_index=True)

    warn_txt = (
        f"**3. सख्त रिस्क और इंट्राडे नियम:** एक समय में केवल 1 ही स्टॉक ऑप्शन लें, एवरेजिंग बिल्कुल न करें, और कुल नुकसान ₹{saved_risk} से ऊपर न जाने दें। "
        "सुबह 9:45 AM से पहले और दोपहर 3:15 PM के बाद कोई पोजीशन न रखें (ओवरनाइट Option Carry सख्त मना है)। "
        "ट्रेड में +15% प्रीमियम मुनाफ़ा दिखते ही Stop-Loss को खरीद भाव (Cost) पर ले आएं।"
    )
    if cv.get('reversals'):
        warn_txt += "\n\n⚠️ **रिवर्सल वॉच (Flip Pressure > 90% — केवल Instant Flip Price टूटने पर देखें):** " + " | ".join(cv['reversals'])
    st.warning(warn_txt)
    st.markdown("---")

    if rel_rows:
        st.subheader(f"Nifty 50 vs Top-{len(rel_rows)} F&O Stocks Relative Strength")
        st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True, height=740)

    if len(res_list) > 0:
        radar_rows = list()
        for r in res_list:
            ep = r['live_price']
            sl_p = ep * (1 - r['sl_pct']/100.0) if r['is_buy'] else ep * (1 + r['sl_pct']/100.0)
            tp_p = ep * (1 + r['target_pct']/100.0) if r['is_buy'] else ep * (1 - r['target_pct']/100.0)
            radar_rows.append({
                'Stock': r['clean_name'],
                'Signal Quality': r['action_badge'],
                'Option Direction': r['direction'],
                'Flip Radar': r['flip_countdown_str'],
                'Instant Flip Level': r['flip_price_str'],
                'Flip Pressure': f"{r['flip_pressure_pct']}%",
                'OOS (5)': f"{r['oos_wins']}/5 ({r['oos_wr']:.0f}%)",
                'Total (15)': f"{r['overall_wr']:.0f}% ({r['total_wins']}/15)",
                'Spot Live (₹)': f"₹{ep:,.2f}",
                'Spot SL (₹)': f"₹{sl_p:,.2f} ({r['sl_pct']:.2f}%)",
                'Spot TP (₹)': f"₹{tp_p:,.2f} ({r['target_pct']:.2f}%)",
                'R:R': f"1:{r['actual_rr']:.2f}"
            })
        st.subheader("F&O Stocks Directional Forecast & Flip Radar (Next 3 Hours / 12 Candles)")
        st.dataframe(pd.DataFrame(radar_rows), use_container_width=True, hide_index=True, height=740)

        tabs = st.tabs([f"{r['action_badge']} | {r['clean_name']}" for r in res_list[:8]])
        for tab, b in zip(tabs, res_list[:8]):
            with tab:
                st.write(f"**Current Block (50c):** {b['curr_start']} to {b['curr_end']} | **Best Historical Match:** {b['hist_start']} to {b['hist_end']}")
                st.info(f"🔄 **Flip Radar:** {b['flip_countdown_str']}  |  🎯 **{b['flip_price_str']}**  |  📊 **Flip Pressure:** {b['flip_pressure_pct']}%")
                fig, axes = plt.subplots(2, 2, figsize=(16, 7), gridspec_kw={'height_ratios': [3, 1]})
                mpf.plot(b['curr_df'], type='candle', volume=axes[1, 0], style='charles', ax=axes[0, 0], warn_too_much_data=200)
                axes[0, 0].set_title(f"{b['clean_name']} - Recent 50 Candles (15m)")
                mpf.plot(b['hist_df'], type='candle', volume=axes[1, 1], style='charles', ax=axes[0, 1], warn_too_much_data=200)
                axes[0, 1].axvline(x=49.5, color='blue', linestyle='--', linewidth=1.8)
                axes[0, 1].set_title(f"{b['clean_name']} - #1 Match ({b['similarity']:.1f}%) + Next 12 Candles")
                plt.tight_layout()
                st.pyplot(fig)
                st.dataframe(pd.DataFrame(b['matches_info']), use_container_width=True, hide_index=True)
