import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import random

# ----------------------------
# SAMPLE DATA GENERATION
# ----------------------------
def get_mock_fund_data(fund_name):
    return {
        "Fund": fund_name,
        "1Y Return": round(random.uniform(-5, 20), 2),
        "3Y Return": round(random.uniform(5, 25), 2),
        "5Y Return": round(random.uniform(10, 30), 2),
        "Risk (Std Dev)": round(random.uniform(5, 20), 2),
        "Sharpe Ratio": round(random.uniform(0.5, 2.0), 2),
        "Expense Ratio": round(random.uniform(0.5, 2.5), 2),
        "Diversification": round(random.uniform(0.3, 1.0), 2),
        "AUM (Cr)": round(random.uniform(1000, 15000), 2)
    }

def predict_fund_quality(fund_data):
    score = 0
    if fund_data["1Y Return"] > 8: score += 10
    if fund_data["3Y Return"] > 12: score += 15
    if fund_data["5Y Return"] > 15: score += 20
    if fund_data["Sharpe Ratio"] > 1: score += 20
    if fund_data["Risk (Std Dev)"] < 12: score += 10
    if fund_data["Expense Ratio"] < 1.5: score += 10
    if fund_data["Diversification"] > 0.6: score += 10
    if fund_data["AUM (Cr)"] > 3000: score += 5

    if score >= 70:
        prediction = "🟢 Excellent (Buy)"
    elif score >= 50:
        prediction = "🟡 Good (Hold)"
    else:
        prediction = "🔴 Avoid (Sell)"

    return prediction, score

# ----------------------------
# TAB 1: FUND OVERLAP
# ----------------------------
def overlap_tab():
    st.header("🔁 Fund Overlap Matrix")

    fund_names = st.text_area("Enter Mutual Fund Names (comma-separated):", 
                              "Axis Bluechip Fund, Parag Parikh Flexicap Fund, SBI Small Cap Fund")
    funds = [f.strip() for f in fund_names.split(",") if f.strip()]
    
    if st.button("Show Overlap"):
        overlap_df = pd.DataFrame(np.random.randint(0, 100, size=(len(funds), len(funds))), 
                                  index=funds, columns=funds)
        for i in range(len(funds)):
            overlap_df.iloc[i, i] = 100  # Self overlap = 100%

        st.subheader("📊 Overlap Percentage Matrix")
        fig = px.imshow(overlap_df, text_auto=True, color_continuous_scale='Blues', aspect="auto")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(overlap_df)

# ----------------------------
# TAB 2: RISK ANALYSIS
# ----------------------------
def risk_tab():
    st.header("⚖️ Risk Analysis")
    st.write("Simulated risk-return chart for selected mutual funds.")

    data = pd.DataFrame({
        "Fund": ["Axis Bluechip Fund", "Parag Parikh Flexicap Fund", "SBI Small Cap Fund", "HDFC Midcap Opportunities Fund"],
        "Return (%)": [12, 15, 18, 14],
        "Risk (Volatility %)": [10, 12, 16, 13]
    })

    fig = px.scatter(data, x="Risk (Volatility %)", y="Return (%)", text="Fund", size="Return (%)",
                     color="Fund", title="Risk vs Return")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data)

# ----------------------------
# TAB 3: SECTOR ALLOCATION
# ----------------------------
def sector_tab():
    st.header("🏭 Sector Allocation Comparison")
    sectors = ["IT", "Financials", "Energy", "Pharma", "FMCG", "Auto"]
    data = pd.DataFrame({
        "Sector": sectors,
        "Axis Bluechip Fund": np.random.randint(5, 25, size=len(sectors)),
        "Parag Parikh Flexicap Fund": np.random.randint(5, 25, size=len(sectors)),
        "SBI Small Cap Fund": np.random.randint(5, 25, size=len(sectors))
    })

    df_melted = data.melt(id_vars="Sector", var_name="Fund", value_name="Allocation %")
    fig = px.bar(df_melted, x="Sector", y="Allocation %", color="Fund", barmode="group")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data)

# ----------------------------
# TAB 4: OPTIMIZED PORTFOLIO
# ----------------------------
def optimization_tab_
