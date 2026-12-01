import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.optimize import minimize

st.set_page_config(layout="wide")
st.title("📊 Mutual Fund Portfolio Analyzer & Optimizer")

# --- Step 1: Manual Fund Input ---
st.subheader("Enter Mutual Fund Names")
fund_input = st.text_area(
    "Enter your mutual fund names (one per line):",
    placeholder="Example:\nAxis Bluechip Fund\nParag Parikh Flexicap Fund\nHDFC Midcap Opportunities Fund"
)

fund_names = [f.strip() for f in fund_input.split("\n") if f.strip()]

# --- Step 2: Simulate Holdings for Each Fund ---
def generate_fake_holdings(fund_name):
    np.random.seed(abs(hash(fund_name)) % (10 ** 6))
    stocks = np.random.choice([
        'Reliance Industries', 'HDFC Bank', 'Infosys', 'ICICI Bank', 'TCS',
        'Larsen & Toubro', 'Bharti Airtel', 'Kotak Mahindra Bank', 'Maruti Suzuki',
        'HUL', 'Axis Bank', 'Sun Pharma', 'ITC', 'Wipro', 'Tech Mahindra',
        'HCL Tech', 'Mahindra & Mahindra', 'Bajaj Finance', 'NTPC', 'ONGC'
    ], size=10, replace=False)
    
    sectors = np.random.choice([
        'IT', 'Financials', 'Energy', 'Auto', 'FMCG',
        'Telecom', 'Healthcare', 'Engineering'
    ], size=10, replace=True)
    
    weights = np.random.dirichlet(np.ones(10)) * 100
    navs = np.round(np.random.uniform(100, 300, size=10), 2)
    
    return pd.DataFrame({'Stock': stocks, 'Sector': sectors, 'Weight': weights, 'NAV': navs})

# --- Step 3: Create Data for All Funds ---
fund_data = {}
if fund_names:
    for name in fund_names:
        fund_data[name] = generate_fake_holdings(name)

if len(fund_data) >= 2:
    names = list(fund_data.keys())
    n = len(names)

    # --- Overlap Calculation ---
    overlap_matrix = np.zeros((n, n))
    overlap_details = {}

    for i, f1 in enumerate(names):
        for j, f2 in enumerate(names):
            set1 = set(fund_data[f1]['Stock'])
            set2 = set(fund_data[f2]['Stock'])
            common = set1.intersection(set2)
            overlap_pct = len(common) / min(len(set1), len(set2)) * 100
            overlap_matrix[i, j] = round(overlap_pct, 2)
            overlap_details[(f1, f2)] = common

    overlap_df = pd.DataFrame(overlap_matrix, index=names, columns=names)
    avg_overlap = np.mean(np.triu(overlap_matrix, 1))
    diversification_score = round(100 - avg_overlap, 2)

    # --- Simulate NAV History (5 Years of Monthly Data) ---
    def simulate_nav_history(fund_name):
        np.random.seed(abs(hash(fund_name)) % (10 ** 6))
        dates = pd.date_range(end=pd.Timestamp.today(), periods=60, freq='M')
        base_nav = np.random.uniform(100, 200)
        monthly_returns = np.random.normal(loc=0.008, scale=0.03, size=len(dates))
        nav_series = base_nav * (1 + monthly_returns).cumprod()
        return pd.DataFrame({'Date': dates, 'NAV': nav_series})

    nav_histories = {f: simulate_nav_history(f) for f in names}

    # --- Tabs Layout ---
    tabs = st.tabs([
        "📁 Portfolio Overview", "📈 Overlap Analysis", 
        "⚡ Risk Analysis", "📆 Returns Analysis",
        "📊 Sector Allocation", "🎯 Optimization", "🔹 Common Holdings"
    ])

    # --- Portfolio Overview ---
    with tabs[0]:
        st.subheader("Portfolio Overview")
        st.write("Funds Entered:", names)
        st.metric("Diversification Score", f"{diversification_score}%")
        st.write("Number of Funds:", len(names))

    # --- Overlap Analysis ---
    with tabs[1]:
        st.subheader("Mutual Fund Overlap Matrix (%)")
        st.dataframe(overlap_df)
        st.subheader("Interactive Heatmap")
        fig = px.imshow(overlap_df, text_auto=True, color_continuous_scale="Blues", aspect="auto")
        st.plotly_chart(fig, use_container_width=True)

    # --- Risk Analysis (Simulated NAVs) ---
    with tabs[2]:
        st.subheader("Simulated Risk (Volatility)")
        risk_data = {f: np.std(fund_data[f]['NAV'].pct_change().fillna(0)) for f in names}
        st.bar_chart(pd.Series(risk_data, name="Volatility"))

    # --- Returns Analysis (New Tab) ---
    with tabs[3]:
        st.subheader("📆 Returns Analysis (Simulated Historical Performance)")
        returns_summary = []
        for f, df in nav_histories.items():
            current_nav = df['NAV'].iloc[-1]
            yearly_nav = df['NAV'].iloc[-12] if len(df) > 12 else df['NAV'].iloc[0]
            six_month_nav = df['NAV'].iloc[-6] if len(df) > 6 else df['NAV'].iloc[0]
            three_year_nav = df['NAV'].iloc[-36] if len(df) > 36 else df['NAV'].iloc[0]
            five_year_nav = df['NAV'].iloc[0]

            def calc_return(start, end): 
                return ((end - start) / start) * 100 if start > 0 else 0

            returns_summary.append({
                'Fund': f,
                '6M Return %': round(calc_return(six_month_nav, current_nav), 2),
                '1Y Return %': round(calc_return(yearly_nav, current_nav), 2),
                '3Y Return %': round(calc_return(three_year_nav, current_nav), 2),
                '5Y Return %': round(calc_return(five_year_nav, current_nav), 2)
            })
        
        returns_df = pd.DataFrame(returns_summary)
        st.dataframe(returns_df, use_container_width=True)

        st.subheader("NAV Trend (Simulated)")
        selected_fund = st.selectbox("Select Fund to View NAV Trend", names)
        fig = px.line(nav_histories[selected_fund], x="Date", y="NAV", title=f"{selected_fund} - NAV Trend")
        st.plotly_chart(fig, use_container_width=True)

    # --- Sector Allocation ---
    with tabs[4]:
        st.subheader("Average Sector Allocation Across Portfolio")
        combined = pd.concat([df.assign(Fund=f) for f, df in fund_data.items()])
        sector_summary = combined.groupby('Sector')['Weight'].mean().sort_values(ascending=False)
        st.bar_chart(sector_summary)

    # --- Optimization (Minimize Overlap) ---
    with tabs[5]:
        st.subheader("Optimized Portfolio Allocation (Minimize Overlap)")
        def objective(weights):
            return weights @ overlap_matrix @ weights.T

        bounds = [(0, 1)] * n
        constraints = {'type': 'eq', 'fun': lambda w: sum(w) - 1}
        result = minimize(objective, x0=np.ones(n)/n, bounds=bounds, constraints=constraints)
        optimized = pd.DataFrame({'Fund': names, 'Optimized Weight': result.x})
        st.dataframe(optimized)

    # --- Common Holdings ---
    with tabs[6]:
        st.subheader("Compare Common Holdings Between Two Funds")
        f1 = st.selectbox("Select Fund 1", names)
        f2 = st.selectbox("Select Fund 2", names)
        if st.button("Show Common Holdings"):
            common = overlap_details.get((f1, f2), set())
            if common:
                st.write(f"🟢 {len(common)} Common Holdings:")
                st.write(", ".join(common))
            else:
                st.warning("No common stocks found.")
else:
    st.info("Enter at least two fund names to analyze.")
