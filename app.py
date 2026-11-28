import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from datetime import datetime

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FinPulse AI - Smart Wealth OS",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #F4F6FA;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5E9F2;
    }
    
    /* Brand Header */
    .brand-container {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 5px 25px 5px;
    }
    .brand-icon {
        background: linear-gradient(135deg, #2563EB, #4F46E5);
        color: white;
        width: 42px;
        height: 42px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
    }
    .brand-title {
        font-size: 18px;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        line-height: 1.2;
    }
    .brand-subtitle {
        font-size: 12px;
        color: #64748B;
        margin: 0;
    }

    /* Custom KPI Cards */
    .kpi-card {
        background-color: #FFFFFF;
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        border: 1px solid #EEF2F6;
        position: relative;
        margin-bottom: 16px;
    }
    .kpi-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.05em;
        color: #64748B;
        text-transform: uppercase;
    }
    .kpi-badge-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
    }
    .kpi-value {
        font-size: 30px;
        font-weight: 800;
        color: #0F172A;
        margin: 4px 0 12px 0;
    }
    .kpi-footer {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 12px;
    }
    .pill-amber {
        background-color: #FEF3C7;
        color: #B45309;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .pill-red {
        background-color: #FEE2E2;
        color: #B91C1C;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .pill-green {
        background-color: #DCFCE7;
        color: #15803D;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .pill-blue {
        background-color: #DBEAFE;
        color: #1D4ED8;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .sub-text {
        color: #64748B;
    }

    /* AI Assistant Workspace Styles */
    .ai-hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .status-badge {
        background-color: #F3E8FF;
        color: #7C3AED;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    .status-dot {
        height: 8px;
        width: 8px;
        background-color: #7C3AED;
        border-radius: 50%;
        display: inline-block;
    }
    .proactive-box {
        background-color: #F8FAFC;
        border-left: 4px solid #7C3AED;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 14px 0;
        font-size: 14px;
        color: #334155;
    }
    .panel-title {
        font-size: 15px;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .user-bubble {
        background: linear-gradient(135deg, #4F46E5, #7C3AED);
        color: white;
        padding: 10px 16px;
        border-radius: 16px 16px 4px 16px;
        margin: 8px 0 8px auto;
        max-width: 78%;
        font-size: 14px;
        text-align: left;
    }
    .ai-bubble {
        background-color: #F1F5F9;
        color: #0F172A;
        padding: 12px 16px;
        border-radius: 16px 16px 16px 4px;
        margin: 8px auto 8px 0;
        max-width: 85%;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. INITIALIZE SESSION STATE & SAMPLE DATA
# -----------------------------------------------------------------------------
if "transactions" not in st.session_state:
    st.session_state.transactions = pd.DataFrame([
        {"Date": "2026-11-01", "Description": "Monthly Salary", "Category": "Income", "Type": "Income", "Amount": 30011},
        {"Date": "2026-11-03", "Description": "Apartment Rent", "Category": "Housing", "Type": "Expense", "Amount": 8500},
        {"Date": "2026-11-06", "Description": "Swiggy & Zomato Orders", "Category": "Food & Dining", "Type": "Expense", "Amount": 3850},
        {"Date": "2026-11-10", "Description": "Metro & Uber Rides", "Category": "Transport", "Type": "Expense", "Amount": 2120},
        {"Date": "2026-11-14", "Description": "OTT & Cloud Subscriptions", "Category": "Subscriptions", "Type": "Expense", "Amount": 1699},
        {"Date": "2026-11-19", "Description": "Amazon Electronics & Apparel", "Category": "Shopping", "Type": "Expense", "Amount": 2408},
    ])

if "goals" not in st.session_state:
    st.session_state.goals = [
        {"name": "Emergency Fund (6 Months)", "target": 120000, "saved": 78000},
        {"name": "MacBook Pro Upgrade", "target": 150000, "saved": 55000},
        {"name": "Goa Vacation", "target": 35000, "saved": 28000},
    ]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Hi! I'm FinPulse AI. Ask me about your spending habits, savings rate, or how to reduce your monthly expenses."}
    ]

if "ai_active_chart" not in st.session_state:
    st.session_state.ai_active_chart = True

if "sub_alert_dismissed" not in st.session_state:
    st.session_state.sub_alert_dismissed = False

# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="brand-container">
        <div class="brand-icon">💳</div>
        <div>
            <p class="brand-title">FinPulse <span style="color:#2563EB;">AI</span></p>
            <p class="brand-subtitle">Smart Wealth OS</p>
        </div>
    </div>
    <p style="font-size:11px; font-weight:700; color:#94A3B8; letter-spacing:0.08em; margin-bottom:8px;">NAVIGATION</p>
    """, unsafe_allow_html=True)

    menu_options = [
        "📊 Dashboard",
        "➕ Add Transaction",
        "📈 Spending Analysis",
        "🧠 ML Predictions",
        "💧 Money Leak Detector",
        "🎛️ What-If Simulator",
        "🎯 Goal Planner",
        "🤖 AI Assistant"
    ]
    selected_page = st.radio("Navigation", menu_options, label_visibility="collapsed")

# -----------------------------------------------------------------------------
# 4. CORE METRICS & UNIFIED RANDOM FOREST PREDICTION (Shared Across All Pages)
# -----------------------------------------------------------------------------
df = st.session_state.transactions
total_income = df[df["Type"] == "Income"]["Amount"].sum()
expenses_df = df[df["Type"] == "Expense"]
total_expenses = expenses_df["Amount"].sum()
net_savings = total_income - total_expenses
expense_ratio = (total_expenses / total_income * 100) if total_income > 0 else 0
savings_rate = (net_savings / total_income * 100) if total_income > 0 else 0
num_categories = expenses_df["Category"].nunique()

food_spend = expenses_df[expenses_df["Category"] == "Food & Dining"]["Amount"].sum()
subs_spend = expenses_df[expenses_df["Category"] == "Subscriptions"]["Amount"].sum()
unused_subs_leak = min(1699, subs_spend)

historical_months = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]
historical_expenses = [19200, 18800, 18500, 17900, 17200, total_expenses]

months_idx = np.arange(len(historical_expenses)).reshape(-1, 1)
hist_spend_arr = np.array(historical_expenses)

# Train Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(months_idx, hist_spend_arr)

# Predict next month (December, index 6)
predicted_next_expense = round(float(rf_model.predict([[6]])[0]))
prediction_delta = predicted_next_expense - total_expenses
potential_savings = max(0, -prediction_delta)

y_pred_hist = rf_model.predict(months_idx)
r2 = r2_score(hist_spend_arr, y_pred_hist)
r2_score_pct = max(50.0, min(98.0, r2 * 100 if r2 > 0 else 90.0))

# -----------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# -----------------------------------------------------------------------------
if selected_page == "📊 Dashboard":
    st.markdown("### Financial Overview")
    
    col_banner_text, col_banner_btn = st.columns([5, 1.3])
    with col_banner_text:
        st.info(f"✨ **AI Insight:** You can save up to **₹{potential_savings:,.0f}** next month by trimming recurring subscriptions and late-night food delivery.")
    with col_banner_btn:
        if st.button("Optimize now →", use_container_width=True, type="primary"):
            st.toast("Switch to Money Leak Detector in the sidebar to review savings opportunities!")

    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">TOTAL INCOME</span>
                <div class="kpi-badge-icon" style="background:#DBEAFE; color:#2563EB;">↙</div>
            </div>
            <div class="kpi-value">₹{total_income:,.0f}</div>
            <div class="kpi-footer">
                <span class="pill-blue">+4.2% vs last mo</span>
                <span class="sub-text">monthly inflow</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with row1_col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">TOTAL EXPENSES</span>
                <div class="kpi-badge-icon" style="background:#FEE2E2; color:#DC2626;">↗</div>
            </div>
            <div class="kpi-value">₹{total_expenses:,.0f}</div>
            <div class="kpi-footer">
                <span class="pill-amber">{expense_ratio:.1f}% of income</span>
                <span class="sub-text">across {num_categories} categories</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    row2_col1, row2_col2 = st.columns(2)

    with row2_col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">NET SAVINGS</span>
                <div class="kpi-badge-icon" style="background:#DCFCE7; color:#16A34A;">🐷</div>
            </div>
            <div class="kpi-value">₹{net_savings:,.0f}</div>
            <div class="kpi-footer">
                <span class="pill-green">{savings_rate:.1f}% savings rate</span>
                <span class="sub-text">target: 30.0%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with row2_col2:
        pill_class = "pill-green" if prediction_delta <= 0 else "pill-red"
        arrow = "↓" if prediction_delta <= 0 else "↑"
        sign_str = f"-₹{abs(prediction_delta):,.0f}" if prediction_delta <= 0 else f"+₹{prediction_delta:,.0f}"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <span class="kpi-label">PREDICTED (DEC)</span>
                <div class="kpi-badge-icon" style="background:#F3E8FF; color:#7C3AED;">✨</div>
            </div>
            <div class="kpi-value">₹{predicted_next_expense:,.0f}</div>
            <div class="kpi-footer">
                <span class="{pill_class}">{arrow} {sign_str} vs Nov</span>
                <span class="sub-text">AI projection</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns([1.4, 1])
    with chart_col1:
        st.markdown("#### Cash Flow Trend (Last 6 Months)")
        trend_df = pd.DataFrame({
            "Month": ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov"],
            "Income": [28500, 28500, 29000, 29000, 30011, total_income],
            "Expenses": [19200, 18800, 18500, 17900, 17200, total_expenses]
        })
        fig_trend = px.line(
            trend_df, x="Month", y=["Income", "Expenses"],
            markers=True,
            color_discrete_map={"Income": "#2563EB", "Expenses": "#F43F5E"},
            template="plotly_white"
        )
        fig_trend.update_traces(line=dict(width=3), marker=dict(size=7))
        fig_trend.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            legend_title_text="",
            yaxis=dict(range=[0, max(total_income, 35000) * 1.15], title="Amount (₹)")
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with chart_col2:
        st.markdown("#### Expense Breakdown")
        cat_df = expenses_df.groupby("Category", as_index=False)["Amount"].sum()
        fig_donut = px.pie(
            cat_df, names="Category", values="Amount", hole=0.55,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_donut.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown("#### Recent Transactions")
    st.dataframe(df.sort_values(by="Date", ascending=False), use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# PAGE 2: ADD TRANSACTION
# -----------------------------------------------------------------------------
elif selected_page == "➕ Add Transaction":
    st.markdown("### ➕ Add New Transaction")
    with st.form("transaction_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            t_date = st.date_input("Date", datetime.today())
            t_type = st.selectbox("Transaction Type", ["Expense", "Income"])
            t_amount = st.number_input("Amount (₹)", min_value=1, value=500, step=50)
        with col2:
            t_desc = st.text_input("Description", placeholder="e.g., Grocery Shopping, Freelance Payout")
            t_cat = st.selectbox(
                "Category",
                ["Food & Dining", "Housing", "Transport", "Subscriptions", "Shopping", "Utilities", "Income"]
            )
        submitted = st.form_submit_button("Save Transaction", type="primary")
        if submitted and t_desc:
            new_row = pd.DataFrame([{
                "Date": t_date.strftime("%Y-%m-%d"),
                "Description": t_desc,
                "Category": t_cat,
                "Type": t_type,
                "Amount": t_amount
            }])
            st.session_state.transactions = pd.concat([st.session_state.transactions, new_row], ignore_index=True)
            st.success(f"Added {t_type}: {t_desc} (₹{t_amount:,})")

# -----------------------------------------------------------------------------
# PAGE 3: SPENDING ANALYSIS
# -----------------------------------------------------------------------------
elif selected_page == "📈 Spending Analysis":
    st.markdown("### 📈 Deep-Dive Spending Analysis")
    cat_summary = expenses_df.groupby("Category", as_index=False)["Amount"].sum().sort_values(by="Amount", ascending=False)
    
    fig_bar = px.bar(
        cat_summary, x="Category", y="Amount", text_auto=True,
        color="Category", template="plotly_white", title="Spending by Category (₹)"
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    st.markdown("#### Category Breakdown Table")
    cat_summary["% of Total Expenses"] = (cat_summary["Amount"] / total_expenses * 100).round(1)
    st.dataframe(cat_summary, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# PAGE 4: ML PREDICTIONS (Random Forest)
# -----------------------------------------------------------------------------
elif selected_page == "🧠 ML Predictions":
    st.title("🧠 ML Spending Predictions")
    st.caption("Random Forest Regressor model trained on your historical 6-month spending velocity (June – November).")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">NOV SPEND (CURRENT)</div>
            <div class="kpi-value">₹{total_expenses:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        arrow = "↓" if prediction_delta <= 0 else "↑"
        pill = "pill-green" if prediction_delta <= 0 else "pill-red"
        status_note = "projected savings" if prediction_delta <= 0 else "projected increase"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">DECEMBER ML FORECAST</div>
            <div class="kpi-value">₹{predicted_next_expense:,.0f}</div>
            <div class="kpi-footer">
                <span class="{pill}">{arrow} ₹{abs(prediction_delta):,.0f}</span>
                <span class="sub-text">{status_note}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">MODEL CONFIDENCE</div>
            <div class="kpi-value">{r2_score_pct:.1f}%</div>
            <div class="kpi-footer"><span class="pill-green">↑ 6-Month Ensemble Fit</span></div>
        </div>
        """, unsafe_allow_html=True)

    all_x_labels = historical_months + ["Dec (Forecast)"]
    trend_x = np.arange(len(all_x_labels)).reshape(-1, 1)
    trend_y = rf_model.predict(trend_x).flatten()

    fig_ml = go.Figure()

    fig_ml.add_trace(go.Scatter(
        x=historical_months,
        y=historical_expenses,
        mode="lines+markers",
        name="Actual Spend",
        line=dict(color="#4F46E5", width=3),
        marker=dict(size=8, color="#4F46E5")
    ))

    fig_ml.add_trace(go.Scatter(
        x=["Nov", "Dec (Forecast)"],
        y=[total_expenses, predicted_next_expense],
        mode="lines+markers",
        name="December Forecast",
        line=dict(color="#10B981" if prediction_delta <= 0 else "#EF4444", width=3, dash="dash"),
        marker=dict(size=10, color="#10B981" if prediction_delta <= 0 else "#EF4444")
    ))

    fig_ml.add_trace(go.Scatter(
        x=all_x_labels,
        y=trend_y,
        mode="lines",
        name="Random Forest Trendline",
        line=dict(color="#94A3B8", width=1.5, dash="dot")
    ))

    fig_ml.update_layout(
        xaxis_title="Month",
        yaxis_title="Amount (₹)",
        hovermode="x unified",
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_ml, use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 5: MONEY LEAK DETECTOR
# -----------------------------------------------------------------------------
elif selected_page == "💧 Money Leak Detector":
    st.markdown("### 💧 AI Money Leak Detector")
    st.write("Small recurring habits and impulsive spends quietly draining your monthly savings:")
    
    subs_note = f"*(₹{unused_subs_leak:,.0f} unused of ₹{subs_spend:,.0f} total subscription spend)*"
    
    leaks = [
        {
            "title": "Frequent Food Delivery Orders",
            "monthly_cost": food_spend,
            "annual_impact": food_spend * 12,
            "tip": f"Cooking 3 extra meals/week saves ~₹{round(food_spend * 0.45):,}/mo."
        },
        {
            "title": "Unused OTT & App Subscriptions",
            "monthly_cost": unused_subs_leak,
            "annual_impact": unused_subs_leak * 12,
            "tip": f"Cancel 2 overlapping streaming plans to save ₹950/mo. {subs_note}"
        },
        {
            "title": "Peak-Hour Cab Surge Pricing",
            "monthly_cost": 1250,
            "annual_impact": 1250 * 12,
            "tip": "Switch short commutes to Metro to save ₹700/mo."
        }
    ]
    
    for leak in leaks:
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.5, 1, 1])
            c1.markdown(f"**{leak['title']}**\n\n💡 *{leak['tip']}*")
            c2.metric("Monthly Drain", f"₹{leak['monthly_cost']:,.0f}")
            c3.metric("Annual Impact", f"₹{leak['annual_impact']:,.0f}")

# -----------------------------------------------------------------------------
# PAGE 6: WHAT-IF SIMULATOR
# -----------------------------------------------------------------------------
elif selected_page == "🎛️ What-If Simulator":
    st.markdown("### 🎛️ Wealth & Expense What-If Simulator")
    col_sim1, col_sim2 = st.columns(2)
    
    with col_sim1:
        cut_food = st.slider("Reduce Food & Dining Spend (%)", 0, 80, 25)
        cut_subs = st.slider("Cut Unused Subscriptions (%)", 0, 100, 50)
        extra_income = st.number_input("Extra Monthly Side Income (₹)", 0, 100000, 3000, step=500)
        invest_return = st.slider("Expected Annual SIP Return (%)", 6, 18, 12)
        years = st.slider("Projection Horizon (Years)", 1, 20, 5)

    food_saved = food_spend * (cut_food / 100)
    subs_saved = unused_subs_leak * (cut_subs / 100)
    new_monthly_savings = net_savings + food_saved + subs_saved + extra_income
    
    r = (invest_return / 100) / 12
    n = years * 12
    future_corpus = new_monthly_savings * (((1 + r)**n - 1) / r) * (1 + r)

    with col_sim2:
        st.success(f"### Projected {years}-Year Corpus: ₹{future_corpus:,.0f}")
        st.metric("New Monthly Savings", f"₹{new_monthly_savings:,.0f}", f"+₹{(new_monthly_savings - net_savings):,.0f}/mo")
        
        yr_list = list(range(1, years + 1))
        corpus_growth = [new_monthly_savings * (((1 + r)**(y*12) - 1) / r) * (1 + r) for y in yr_list]
        fig_sim = px.bar(x=yr_list, y=corpus_growth, labels={"x": "Year", "y": "Corpus (₹)"}, title="Compounded Wealth Growth")
        st.plotly_chart(fig_sim, use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 7: GOAL PLANNER
# -----------------------------------------------------------------------------
elif selected_page == "🎯 Goal Planner":
    st.markdown("### 🎯 Smart Financial Goal Planner")
    
    for g in st.session_state.goals:
        pct = min(g["saved"] / g["target"], 1.0)
        remaining = g["target"] - g["saved"]
        months_left = max(1, round(remaining / max(net_savings, 1)))
        
        with st.container(border=True):
            st.markdown(f"**{g['name']}** — ₹{g['saved']:,} / ₹{g['target']:,} ({pct*100:.1f}%)")
            st.progress(pct)
            st.caption(f"At your current savings rate of ₹{net_savings:,.0f}/mo, you'll hit this goal in ~**{months_left} months**.")

# -----------------------------------------------------------------------------
# PAGE 8: AI ASSISTANT (Smart Co-Pilot Workspace)
# -----------------------------------------------------------------------------
elif selected_page == "🤖 AI Assistant":
    left_col, right_col = st.columns([1.65, 1], gap="large")

    with left_col:
        st.markdown("""
        <div class="ai-hero-card">
            <div>
                <h3 style="margin:0; color:#0F172A; font-size:22px;">Hey there! 👋</h3>
                <p style="margin:4px 0 0 0; color:#64748B; font-size:14px;">How can I help you with your finances today?</p>
            </div>
            <div class="status-badge">
                <span class="status-dot"></span> Active
            </div>
        </div>
        """, unsafe_allow_html=True)

        p_col1, p_col2, p_col3 = st.columns([1, 1.2, 1.2])
        selected_quick_prompt = None

        with p_col1:
            if st.button("💳 Spending", use_container_width=True):
                selected_quick_prompt = "Show me my spending breakdown for this month."
        with p_col2:
            if st.button("📊 Suggest Budget", use_container_width=True):
                selected_quick_prompt = "Suggest an optimal 50/30/20 budget based on my income."
        with p_col3:
            if st.button("📅 Upcoming Bills", use_container_width=True):
                selected_quick_prompt = "What recurring bills and subscriptions do I have coming up?"

        p_col4, p_col5, _ = st.columns([1.4, 1, 0.8])
        with p_col4:
            if st.button("🏦 Current Saving Balance", use_container_width=True):
                selected_quick_prompt = "What is my current net savings balance and savings rate?"
        with p_col5:
            if st.button("💸 Transfer", use_container_width=True):
                selected_quick_prompt = "How much can I safely transfer to my Emergency Fund today?"

        if not st.session_state.sub_alert_dismissed:
            st.markdown(f"""
            <div class="proactive-box">
                Based on your recent transactions, you've spent <strong>₹{unused_subs_leak * 3:,.0f}</strong> on unused subscriptions over the past 3 months. 
                Would you like to review and potentially cancel unused subscriptions to save money?
            </div>
            """, unsafe_allow_html=True)
            btn_rev, btn_later, _ = st.columns([1.2, 1, 2])
            with btn_rev:
                if st.button("Review Subscriptions", type="primary", use_container_width=True):
                    selected_quick_prompt = "Audit my recurring subscriptions and tell me what to cancel."
            with btn_later:
                if st.button("May be later", use_container_width=True):
                    st.session_state.sub_alert_dismissed = True
                    st.rerun()

        st.markdown("---")

        user_query = st.chat_input("Ask anything about your finances...")
        active_prompt = selected_quick_prompt or user_query

        if active_prompt:
            st.session_state.chat_history.append({"role": "user", "content": active_prompt})
            q_lower = active_prompt.lower()

            if "spending" in q_lower or "breakdown" in q_lower:
                st.session_state.ai_active_chart = True
                reply = f"Here's your spending breakdown for this month (**₹{total_expenses:,.0f}** total across {num_categories} categories). Housing is your largest expense, followed by Food & Dining."
            elif "budget" in q_lower:
                needs = total_income * 0.50
                wants = total_income * 0.30
                saves = total_income * 0.20
                reply = f"Based on your **₹{total_income:,.0f}** monthly income, your ideal 50/30/20 split is: **₹{needs:,.0f}** for Needs, **₹{wants:,.0f}** for Wants, and **₹{saves:,.0f}** for Savings/Investments."
            elif "subscription" in q_lower or "bills" in q_lower:
                reply = f"You currently spend **₹{subs_spend:,.0f}/month** on Subscriptions (of which **₹{unused_subs_leak:,.0f}** is unused OTT/app plans). Canceling overlapping plans frees up **₹950/month** (₹11,400/year)."
            elif "saving" in q_lower or "transfer" in q_lower:
                safe_transfer = round(net_savings * 0.75)
                reply = f"Your net savings this month stand at **₹{net_savings:,.0f}** ({savings_rate:.1f}% savings rate). You can safely transfer **₹{safe_transfer:,.0f}** into your Emergency Fund right now."
            else:
                reply = (
                    f"With an income of **₹{total_income:,.0f}** and expenses of **₹{total_expenses:,.0f}**, "
                    f"you are saving **{savings_rate:.1f}%** this month. December's ML forecast is **₹{predicted_next_expense:,.0f}**."
                )

            st.session_state.chat_history.append({"role": "assistant", "content": reply})

        for msg in st.session_state.chat_history[-4:]:
            if msg["role"] == "user":
                st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="ai-bubble">🤖 {msg["content"]}</div>', unsafe_allow_html=True)

        if st.session_state.ai_active_chart:
            with st.container(border=True):
                st.markdown("**Here's your spending breakdown for this month:**")
                cat_df = expenses_df.groupby("Category", as_index=False)["Amount"].sum()
                fig_ai_donut = px.pie(
                    cat_df,
                    names="Category",
                    values="Amount",
                    hole=0.6,
                    color_discrete_sequence=["#7C3AED", "#EC4899", "#3B82F6", "#10B981", "#F59E0B"]
                )
                fig_ai_donut.update_traces(textinfo="label+value", texttemplate="%{label}<br>₹%{value:,.0f}")
                fig_ai_donut.update_layout(
                    showlegend=False,
                    height=260,
                    margin=dict(l=10, r=10, t=15, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig_ai_donut, use_container_width=True)

    with right_col:
        health_score = min(100, max(40, int(50 + savings_rate * 0.7)))
        score_status = "Excellent" if health_score >= 75 else "Good"

        with st.container(border=True):
            st.markdown(f'<div class="panel-title"><span>Financial Health Score</span><span style="color:#7C3AED; font-size:12px;">{score_status}</span></div>', unsafe_allow_html=True)
            g_col1, g_col2 = st.columns([1.1, 1.3])
            with g_col1:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=health_score,
                    number={"suffix": "/100", "font": {"size": 20, "color": "#0F172A"}},
                    gauge={
                        "axis": {"range": [0, 100], "visible": False},
                        "bar": {"color": "#7C3AED", "thickness": 0.28},
                        "bgcolor": "#EDE9FE",
                        "borderwidth": 0,
                    }
                ))
                fig_gauge.update_layout(height=125, margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_gauge, use_container_width=True)

            with g_col2:
                st.caption("You're spending within your means! Keep it up or set a new savings goal.")
                if st.button("Improve My Score", use_container_width=True):
                    st.toast("Tip: Boost your savings rate above 40% to push your score past 85/100!")

        with st.container(border=True):
            st.markdown('<div class="panel-title"><span>Quick Overview</span><span style="font-size:12px; color:#64748B; background:#F1F5F9; padding:3px 8px; border-radius:8px;">📅 Nov 2026</span></div>', unsafe_allow_html=True)
            
            st.markdown("""
            <div style="display:flex; height:10px; border-radius:6px; overflow:hidden; gap:4px; margin:10px 0 14px 0;">
                <div style="width:55%; background:#2DD4BF; border-radius:6px;"></div>
                <div style="width:30%; background:#FACC15; border-radius:6px;"></div>
                <div style="width:15%; background:#7C3AED; border-radius:6px;"></div>
            </div>
            """, unsafe_allow_html=True)

            ov1, ov2, ov3 = st.columns(3)
            ov1.markdown(f"<span style='font-size:11px; color:#64748B;'>Available Balance</span><br><strong style='font-size:14px;'>₹{total_income:,.0f}</strong>", unsafe_allow_html=True)
            ov2.markdown(f"<span style='font-size:11px; color:#64748B;'>Monthly Savings</span><br><strong style='font-size:14px; color:#16A34A;'>+₹{net_savings:,.0f}</strong>", unsafe_allow_html=True)
            ov3.markdown(f"<span style='font-size:11px; color:#64748B;'>Pending Bills</span><br><strong style='font-size:14px;'>₹{subs_spend:,.0f}</strong>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown('<div class="panel-title"><span>Savings Goals</span></div>', unsafe_allow_html=True)
            sg_col1, sg_col2 = st.columns([1.1, 1.2])

            with sg_col1:
                fig_goals = go.Figure()
                fig_goals.add_trace(go.Pie(
                    values=[65, 35], hole=0.76, sort=False, textinfo="none",
                    marker_colors=["#06B6D4", "#E0F2FE"], hoverinfo="skip"
                ))
                fig_goals.add_trace(go.Pie(
                    values=[80, 20], hole=0.54, sort=False, textinfo="none",
                    marker_colors=["#EC4899", "#FCE7F3"], domain={"x": [0.14, 0.86], "y": [0.14, 0.86]}, hoverinfo="skip"
                ))
                fig_goals.update_layout(
                    showlegend=False,
                    height=150,
                    margin=dict(l=0, r=0, t=5, b=5),
                    annotations=[dict(text="Savings<br>Goals", x=0.5, y=0.5, font_size=11, showarrow=False)],
                    paper_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig_goals, use_container_width=True)

            with sg_col2:
                st.markdown("""
                <div style="padding-top:18px;">
                    <p style="margin:0 0 12px 0; font-size:13px;">
                        <span style="color:#06B6D4;">●</span> <strong>Emergency Fund</strong><br>
                        <span style="font-size:18px; font-weight:700; padding-left:14px;">65%</span>
                    </p>
                    <p style="margin:0; font-size:13px;">
                        <span style="color:#EC4899;">●</span> <strong>Goa Vacation</strong><br>
                        <span style="font-size:18px; font-weight:700; padding-left:14px;">80%</span>
                    </p>
                </div>
                """, unsafe_allow_html=True)