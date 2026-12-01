import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.optimize import minimize

st.set_page_config(layout="wide")
st.title("📊 Advanced Mutual Fund Portfolio Analyzer & Optimizer (Tabbed Version)")

# Step 1: Upload Fund Data
uploaded_files = st.file_uploader(
    "Upload Fund CSVs (Columns: Stock, Sector, Weight, NAV)",
    accept_multiple_files=True
)

fund_data = {}
fund_sectors = {}
fund_nav = {}

if uploaded_files:
    for file in uploaded_files:
        df = pd.read_csv(file)
        fund_name = file.name
        fund_data[fund_name] = df['Stock'].tolist()
        fund_sectors[fund_name] = df[['Stock','Sector','Weight']]
        if 'NAV' in df.columns:
            fund_nav[fund_name] = df['NAV']

if fund_data and len(fund_data) >= 2:
    fund_names = list(fund_data.keys())
    n = len(fund_names)

    # Overlap matrix
    overlap_matrix = np.zeros((n,n))
    overlap_details = {}
    for i, f1 in enumerate(fund_names):
        for j, f2 in enumerate(fund_names):
            set1, set2 = set(fund_data[f1]), set(fund_data[f2])
            common = set1.intersection(set2)
            overlap_percentage = len(common)/min(len(set1), len(set2))*100
            overlap_matrix[i,j] = round(overlap_percentage,2)
            overlap_details[(f1,f2)] = common
    overlap_df = pd.DataFrame(overlap_matrix, index=fund_names, columns=fund_names)
    avg_overlap = np.mean(np.triu(overlap_matrix,1))
    diversification_score = round(100 - avg_overlap,2)

    # Tabs
    tabs = st.tabs(["📁 Portfolio Overview", "📈 Overlap Analysis", "⚡ Risk Analysis", 
                    "📊 Sector Allocation", "🎯 Optimization", "🔹 Common Holdings"])

    # --------- Portfolio Overview Tab ---------
    with tabs[0]:
        st.subheader("Portfolio Overview")
        st.write("Funds Uploaded:", fund_names)
        st.write("Diversification Score:", diversification_score)

    # --------- Overlap Analysis Tab ---------
    with tabs[1]:
        st.subheader("Mutual Fund Overlap Matrix (%)")
        st.dataframe(overlap_df)

        st.subheader("Heatmap")
        plt.figure(figsize=(8,6))
        sns.heatmap(overlap_df, annot=True, cmap="YlGnBu", fmt=".1f")
        st.pyplot(plt)

        st.subheader("Interactive Heatmap")
        fig = px.imshow(overlap_df, text_auto=True, color_continuous_scale='Blues', aspect="auto")
        st.plotly_chart(fig, use_container_width=True)

    # --------- Risk Analysis Tab ---------
    with tabs[2]:
        if fund_nav:
            returns_df = pd.DataFrame({f: nav.pct_change() for f, nav in fund_nav.items()})
            fund_risk = returns_df.std()
            correlation_matrix = returns_df.corr()
            st.subheader("Fund Volatility (Std Dev of Returns)")
            st.dataframe(fund_risk)
            st.subheader("Correlation Matrix")
            st.dataframe(correlation_matrix)
        else:
            st.info("NAV data not available for risk analysis.")

    # --------- Sector Allocation Tab ---------
    with tabs[3]:
        st.subheader("Sector Allocation Across Portfolio")
        sector_df = pd.concat([df.assign(Fund=f) for f, df in fund_sectors.items()])
        sector_summary = sector_df.groupby('Sector')['Weight'].mean().sort_values(ascending=False)
        st.bar_chart(sector_summary)

    # --------- Optimization Tab ---------
    with tabs[4]:
        st.subheader("Optimized Portfolio Allocation")
        def objective(weights):
            return weights @ overlap_matrix @ weights.T
        bounds = [(0,1) for _ in range(n)]
        constraints = {'type':'eq', 'fun': lambda w: sum(w)-1}
        result = minimize(objective, x0=np.ones(n)/n, bounds=bounds, constraints=constraints)
        optimized_weights = result.x
        st.dataframe(pd.DataFrame({'Fund': fund_names, 'Optimized Weight': optimized_weights}))

    # --------- Common Holdings Tab ---------
    with tabs[5]:
        st.subheader("See Common Holdings Between Two Funds")
        f1_select = st.selectbox("Select Fund 1", fund_names)
        f2_select = st.selectbox("Select Fund 2", fund_names)
        if st.button("Show Common Stocks"):
            common_stocks = overlap_details.get((f1_select,f2_select), set())
            if common_stocks:
                st.write(f"Number of Common Stocks: {len(common_stocks)}")
                st.write(", ".join(list(common_stocks)))
            else:
                st.write("No common stocks between these two funds.")

else:
    st.info("Upload at least 2 fund CSVs to analyze and optimize portfolio.")