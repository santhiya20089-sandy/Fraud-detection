import streamlit as st
from scoring import score
from features import TX_TYPES, MERCHANTS, COUNTRIES

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️")
st.title("🛡️ Fraud Detection Dashboard")

amount = st.number_input("Amount", min_value=1.0, value=250.0)
hour = st.slider("Hour of day", 0, 23, 14)
tx_type = st.selectbox("Transaction type", TX_TYPES)
merchant = st.selectbox("Merchant category", MERCHANTS)
country = st.selectbox("Country", COUNTRIES)
device_risk = st.slider("Device risk score", 0.0, 1.0, 0.1)
ip_risk = st.slider("IP risk score", 0.0, 1.0, 0.1)

if st.button("Score transaction"):
    r = score(dict(amount=amount, hour=hour, tx_type=tx_type, merchant=merchant,
                   country=country, device_risk=device_risk, ip_risk=ip_risk))
    st.metric("Fraud probability", f"{r['fraud_probability']:.1%}")
    if r["flagged"]:
        st.error("🚨 FLAGGED as suspicious")
        st.subheader("Why was it flagged?")
        for x in r["reasons"]:
            st.write(f"**{x['feature']}** {x['direction']} ({x['impact']:+})")
    else:
        st.success("✅ Looks legitimate")
