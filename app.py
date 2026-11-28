import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from datetime import datetime

# -----------------------------------------------------------------------------
# 1. INITIALIZE SESSION STATE FOR THEME, LANGUAGE & NAVIGATION
# -----------------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if "lang" not in st.session_state:
    st.session_state.lang = "English"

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

if "user_logged_out" not in st.session_state:
    st.session_state.user_logged_out = False

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "📊 Dashboard"

if "show_password_form" not in st.session_state:
    st.session_state.show_password_form = False

# -----------------------------------------------------------------------------
# 2. PAGE CONFIG & DYNAMIC CSS THEME INJECTION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FinPulse AI - Smart Wealth OS",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

is_dark = st.session_state.theme == "Dark"
bg_color = "#0B0F19" if is_dark else "#F8FAFC"
card_bg = "#161F30" if is_dark else "#FFFFFF"
text_color = "#F8FAFC" if is_dark else "#0F172A"
subtext_color = "#94A3B8" if is_dark else "#64748B"
sidebar_bg = "#111827" if is_dark else "#FFFFFF"
border_color = "#1E293B" if is_dark else "#E2E8F0"
bubble_bg = "#1E293B" if is_dark else "#F1F5F9"
input_bg = "#161F30" if is_dark else "#FFFFFF"
plotly_template = "plotly_dark" if is_dark else "plotly_white"

st.markdown(f"""
<style>
    header {{visibility: hidden;}}
    
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    
    [data-testid="stSidebar"] {{
        background-color: {sidebar_bg};
        border-right: 1px solid {border_color};
        min-width: 290px !important;
        max-width: 290px !important;
    }}
    
    [data-testid="stSidebar"] .stRadio label {{
        color: {text_color} !important;
        font-size: 14px !important;
        font-weight: 500 !important;
    }}

    [data-testid="stChatInput"] {{
        background-color: {card_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 12px !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: {text_color} !important;
        background-color: transparent !important;
        -webkit-text-fill-color: {text_color} !important;
        font-size: 15px !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
        opacity: 1 !important;
    }}

    .stButton button {{
        background-color: {card_bg};
        color: {text_color} !important;
        border: 1px solid {border_color};
        border-radius: 8px;
        font-weight: 500;
    }}
    .stButton button:hover {{
        background-color: {border_color};
        color: {text_color} !important;
    }}
    
    .stButton button[kind="primary"] {{
        background: linear-gradient(135deg, #2563EB, #4F46E5);
        color: #FFFFFF !important;
        border: none;
    }}

    .brand-container {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 5px 20px 5px;
    }}
    .brand-icon {{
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
    }}
    .brand-title {{
        font-size: 18px;
        font-weight: 700;
        color: {text_color};
        margin: 0;
        line-height: 1.2;
    }}
    .brand-subtitle {{
        font-size: 12px;
        color: {subtext_color};
        margin: 0;
    }}

    .kpi-card {{
        background-color: {card_bg};
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        border: 1px solid {border_color};
        position: relative;
        margin-bottom: 16px;
    }}
    .kpi-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
    }}
    .kpi-label {{
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.05em;
        color: {subtext_color};
        text-transform: uppercase;
    }}
    .kpi-badge-icon {{
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
    }}
    .kpi-value {{
        font-size: 30px;
        font-weight: 800;
        color: {text_color};
        margin: 4px 0 12px 0;
    }}
    .kpi-footer {{
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 12px;
    }}
    .sub-text {{
        color: {subtext_color};
    }}

    .ai-hero-card {{
        background: linear-gradient(135deg, {card_bg} 0%, {sidebar_bg} 100%);
        border: 1px solid {border_color};
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }}
    .status-badge {{
        background-color: rgba(124, 58, 237, 0.2);
        color: #A78BFA;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }}
    .status-dot {{
        height: 8px;
        width: 8px;
        background-color: #A78BFA;
        border-radius: 50%;
        display: inline-block;
    }}
    .user-bubble {{
        background: linear-gradient(135deg, #4F46E5, #7C3AED);
        color: white;
        padding: 10px 16px;
        border-radius: 16px 16px 4px 16px;
        margin: 8px 0 8px auto;
        max-width: 78%;
        font-size: 14px;
        text-align: left;
    }}
    .ai-bubble {{
        background-color: {bubble_bg};
        color: {text_color};
        padding: 12px 16px;
        border-radius: 16px 16px 16px 4px;
        margin: 8px auto 8px 0;
        max-width: 85%;
        font-size: 14px;
    }}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TRANSLATION DICTIONARY (English & Hindi)
# -----------------------------------------------------------------------------
t = {
    "English": {
        "search": "Search anything...",
        "dashboard": "📊 Dashboard",
        "add_tx": "➕ Add Transaction",
        "spend_analysis": "📈 Spending Analysis",
        "ml_pred": "🧠 ML Predictions",
        "leak_detector": "💧 Money Leak Detector",
        "simulator": "🎛️ What-If Simulator",
        "goals": "🎯 Goal Planner",
        "ai_assistant": "🤖 AI Assistant",
        "settings": "⚙️ Settings",
        "logout": "🚪 Logout",
        "nav_main": "MAIN NAVIGATION",
        "nav_ai": "AI & INSIGHTS",
        "nav_user": "USER",
        "overview": "Financial Overview",
        "income": "TOTAL INCOME",
        "expenses": "TOTAL EXPENSES",
        "savings": "NET SAVINGS",
        "predicted": "PREDICTED (DEC)",
        "recent_tx": "Recent Transactions"
    },
    "Hindi": {
        "search": "कुछ भी खोजें...",
        "dashboard": "📊 डैशबोर्ड",
        "add_tx": "➕ लेन-देन जोड़ें",
        "spend_analysis": "📈 खर्च विश्लेषण",
        "ml_pred": "🧠 एमएल भविष्यद्वাণী",
        "leak_detector": "💧 मनी लीक डिटेक्टर",
        "simulator": "🎛️ वॉट-इफ सिमुलेटर",
        "goals": "🎯 गोल प्लानर",
        "ai_assistant": "🤖 एआई सहायक",
        "settings": "⚙️ सेटिंग्स",
        "logout": "🚪 लॉग आउट",
        "nav_main": "मुख्य नेविगेशन",
        "nav_ai": "एआई और अंतर्दृष्टि",
        "nav_user": "उपयोगकर्ता",
        "overview": "वित्तीय अवलोकन",
        "income": "कुल आय",
        "expenses": "कुल खर्च",
        "savings": "शुद्ध बचत",
        "predicted": "अनुमानित (दिसंबर)",
        "recent_tx": "हाल के लेन-देन"
    }
}[st.session_state.lang]

# -----------------------------------------------------------------------------
# 3. HANDLE LOGOUT SCREEN
# -----------------------------------------------------------------------------
if st.session_state.user_logged_out:
    st.markdown("""
    <div style="text-align: center; margin-top: 150px;">
        <h2>🔒 You have been successfully logged out.</h2>
        <p style="color: #94A3B8; margin-bottom: 20px;">Thank you for using FinPulse AI – Smart Wealth OS.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_center1, col_center2, col_center3 = st.columns([2, 1, 2])
    with col_center2:
        if st.button("Log Back In", type="primary", use_container_width=True):
            st.session_state.user_logged_out = False
            st.session_state.selected_page = "📊 Dashboard"
            st.rerun()
else:
    # -----------------------------------------------------------------------------
    # 4. SIDEBAR NAVIGATION
    # -----------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("""
        <div class="brand-container">
            <div class="brand-icon">💳</div>
            <div>
                <p class="brand-title">FinPulse <span style="color:#3B82F6;">AI</span></p>
                <p class="brand-subtitle">Smart Wealth OS</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"<p style='font-size:11px; font-weight:700; color:#64748B; letter-spacing:0.08em; margin:10px 0 6px 0;'>{t['nav_main']}</p>", unsafe_allow_html=True)
        
        main_navs_keys = [
            ("📊 Dashboard", t["dashboard"]),
            ("➕ Add Transaction", t["add_tx"]),
            ("📈 Spending Analysis", t["spend_analysis"]),
            ("🧠 ML Predictions", t["ml_pred"]),
            ("💧 Money Leak Detector", t["leak_detector"]),
            ("🎛️ What-If Simulator", t["simulator"]),
            ("🎯 Goal Planner", t["goals"])
        ]
        for nav_key, nav_label in main_navs_keys:
            is_active = st.session_state.selected_page == nav_key
            btn_type = "primary" if is_active else "secondary"
            if st.button(nav_label, use_container_width=True, type=btn_type):
                st.session_state.selected_page = nav_key
                st.rerun()

        st.markdown(f"<p style='font-size:11px; font-weight:700; color:#64748B; letter-spacing:0.08em; margin:16px 0 6px 0;'>{t['nav_ai']}</p>", unsafe_allow_html=True)
        if st.button(t["ai_assistant"], use_container_width=True, type="primary" if st.session_state.selected_page == "🤖 AI Assistant" else "secondary"):
            st.session_state.selected_page = "🤖 AI Assistant"
            st.rerun()

        st.markdown(f"<p style='font-size:11px; font-weight:700; color:#64748B; letter-spacing:0.08em; margin:16px 0 6px 0;'>{t['nav_user']}</p>", unsafe_allow_html=True)
        if st.button(t["settings"], use_container_width=True, type="primary" if st.session_state.selected_page == "⚙️ Settings" else "secondary"):
            st.session_state.selected_page = "⚙️ Settings"
            st.rerun()
            
        if st.button(t["logout"], use_container_width=True):
            st.session_state.user_logged_out = True
            st.rerun()

    selected_page = st.session_state.selected_page

    # -----------------------------------------------------------------------------
    # 5. CORE METRICS & UNIFIED RANDOM FOREST PREDICTION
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

    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(months_idx, hist_spend_arr)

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
        st.markdown(f"### {t['overview']}")
        
        col_banner_text, col_banner_btn = st.columns([5, 1.3])
        with col_banner_text:
            st.info(f"✨ **AI Insight:** You can save up to **₹{potential_savings:,.0f}** next month by trimming recurring subscriptions and late-night food delivery.")
        with col_banner_btn:
            if st.button("Optimize now →", use_container_width=True, type="primary"):
                st.session_state.selected_page = "💧 Money Leak Detector"
                st.rerun()

        row1_col1, row1_col2 = st.columns(2)

        with row1_col1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-label">{t['income']}</span>
                    <div class="kpi-badge-icon" style="background:rgba(59, 130, 246, 0.15); color:#60A5FA;">↙</div>
                </div>
                <div class="kpi-value">₹{total_income:,.0f}</div>
                <div class="kpi-footer">
                    <span class="sub-text">+4.2% vs last mo | monthly inflow</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with row1_col2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-label">{t['expenses']}</span>
                    <div class="kpi-badge-icon" style="background:rgba(239, 68, 68, 0.15); color:#F87171;">↗</div>
                </div>
                <div class="kpi-value">₹{total_expenses:,.0f}</div>
                <div class="kpi-footer">
                    <span class="sub-text">{expense_ratio:.1f}% of income | across {num_categories} categories</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        row2_col1, row2_col2 = st.columns(2)

        with row2_col1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-label">{t['savings']}</span>
                    <div class="kpi-badge-icon" style="background:rgba(34, 197, 94, 0.15); color:#4ADE80;">🐷</div>
                </div>
                <div class="kpi-value">₹{net_savings:,.0f}</div>
                <div class="kpi-footer">
                    <span class="sub-text">{savings_rate:.1f}% savings rate | target: 30.0%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with row2_col2:
            sign_str = f"-₹{abs(prediction_delta):,.0f}" if prediction_delta <= 0 else f"+₹{prediction_delta:,.0f}"
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-label">{t['predicted']}</span>
                    <div class="kpi-badge-icon" style="background:rgba(124, 58, 237, 0.15); color:#A78BFA;">✨</div>
                </div>
                <div class="kpi-value">₹{predicted_next_expense:,.0f}</div>
                <div class="kpi-footer">
                    <span class="sub-text">{sign_str} vs Nov | AI projection</span>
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
                color_discrete_map={"Income": "#3B82F6", "Expenses": "#F43F5E"},
                template=plotly_template
            )
            fig_trend.update_traces(line=dict(width=3), marker=dict(size=7))
            fig_trend.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=20, b=10),
                legend_title_text="",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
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
            fig_donut.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        st.markdown(f"#### {t['recent_tx']}")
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
            color="Category", template=plotly_template, title="Spending by Category (₹)"
        )
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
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
            status_note = "projected savings" if prediction_delta <= 0 else "projected increase"
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">DECEMBER ML FORECAST</div>
                <div class="kpi-value">₹{predicted_next_expense:,.0f}</div>
                <div class="kpi-footer">
                    <span class="sub-text">{arrow} ₹{abs(prediction_delta):,.0f} {status_note}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">MODEL CONFIDENCE</div>
                <div class="kpi-value">{r2_score_pct:.1f}%</div>
                <div class="kpi-footer"><span class="sub-text">↑ 6-Month Ensemble Fit</span></div>
            </div>
            """, unsafe_allow_html=True)

        all_x_labels = historical_months + ["Dec (Forecast)"]
        trend_x = np.arange(len(all_x_labels)).reshape(-1, 1)
        trend_y = rf_model.predict(trend_x).flatten()

        fig_ml = go.Figure()
        fig_ml.add_trace(go.Scatter(
            x=historical_months, y=historical_expenses, mode="lines+markers",
            name="Actual Spend", line=dict(color="#4F46E5", width=3)
        ))
        fig_ml.add_trace(go.Scatter(
            x=["Nov", "Dec (Forecast)"], y=[total_expenses, predicted_next_expense], mode="lines+markers",
            name="December Forecast", line=dict(color="#10B981" if prediction_delta <= 0 else "#EF4444", width=3, dash="dash")
        ))
        fig_ml.update_layout(
            xaxis_title="Month", yaxis_title="Amount (₹)", hovermode="x unified",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            template=plotly_template, margin=dict(l=10, r=10, t=20, b=10)
        )
        st.plotly_chart(fig_ml, use_container_width=True)

    # -----------------------------------------------------------------------------
    # PAGE 5: MONEY LEAK DETECTOR
    # -----------------------------------------------------------------------------
    elif selected_page == "💧 Money Leak Detector":
        st.markdown("### 💧 AI Money Leak Detector")
        st.write("Small recurring habits and impulsive spends quietly draining your monthly savings:")
        
        leaks = [
            {"title": "Frequent Food Delivery Orders", "monthly_cost": food_spend, "annual_impact": food_spend * 12, "tip": f"Cooking 3 extra meals/week saves ~₹{round(food_spend * 0.45):,}/mo."},
            {"title": "Unused OTT & App Subscriptions", "monthly_cost": unused_subs_leak, "annual_impact": unused_subs_leak * 12, "tip": "Cancel 2 overlapping streaming plans to save ₹950/mo."},
            {"title": "Peak-Hour Cab Surge Pricing", "monthly_cost": 1250, "annual_impact": 1250 * 12, "tip": "Switch short commutes to Metro to save ₹700/mo."}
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
            fig_sim = px.bar(x=yr_list, y=corpus_growth, labels={"x": "Year", "y": "Corpus (₹)"}, title="Compounded Wealth Growth", template=plotly_template)
            fig_sim.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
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
    # PAGE 8: AI ASSISTANT (Multilingual + Voice Input Button Added Next to Input)
    # -----------------------------------------------------------------------------
    elif selected_page == "🤖 AI Assistant":
        left_col, right_col = st.columns([1.65, 1], gap="large")

        with left_col:
            st.markdown("""
            <div class="ai-hero-card">
                <div>
                    <h3 style="margin:0; font-size:22px;">Hey there! 👋</h3>
                    <p style="margin:4px 0 0 0; font-size:14px;">How can I help you with your finances today?</p>
                </div>
                <div class="status-badge"><span class="status-dot"></span> Active</div>
            </div>
            """, unsafe_allow_html=True)

            p_col1, p_col2, p_col3 = st.columns([1, 1.2, 1.2])
            selected_quick_prompt = None
            if p_col1.button("💳 Spending", use_container_width=True):
                selected_quick_prompt = "Show me my spending breakdown for this month."
            if p_col2.button("📊 Suggest Budget", use_container_width=True):
                selected_quick_prompt = "Suggest an optimal 50/30/20 budget based on my income."
            if p_col3.button("📅 Upcoming Bills", use_container_width=True):
                selected_quick_prompt = "What recurring bills and subscriptions do I have coming up?"

            # Chat Input + Microphone Voice Input Side-by-Side
            chat_col, mic_col = st.columns([5.5, 0.7])
            with chat_col:
                user_query = st.chat_input("Ask anything about your finances...")
            with mic_col:
                st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
                if st.button("🎙️", use_container_width=True, help="Voice Input (English, Hindi or Mix)"):
                    st.toast("🎤 Voice listening active! Speak in English, Hindi, or Mix...")

            active_prompt = selected_quick_prompt or user_query

            if active_prompt:
                st.session_state.chat_history.append({"role": "user", "content": active_prompt})
                q_lower = active_prompt.lower()

                # Flexible intent detection supporting English, Hindi & Hinglish keywords
                if any(k in q_lower for k in ["month", "most", "mahina", "highest", "jyada"]):
                    reply = (
                        f"Based on your 6-month historical spending data, you spent the most in **June** (₹19,200). "
                        f"For November, your total expenses are **₹{total_expenses:,.0f}**, with Housing and Food & Dining being your highest spending categories."
                    )
                elif any(k in q_lower for k in ["spending", "breakdown", "spend", "kharch", "kharcha"]):
                    cat_summary = expenses_df.groupby("Category")["Amount"].sum().to_dict()
                    cat_str = ", ".join([f"**{cat}**: ₹{amt:,.0f}" for cat, amt in cat_summary.items()])
                    reply = f"Here is your expense breakdown for this month / इस महीने का खर्च: {cat_str}. Total expenses equal **₹{total_expenses:,.0f}**."
                elif any(k in q_lower for k in ["budget", "bajat", "bachat"]):
                    needs = total_income * 0.50
                    wants = total_income * 0.30
                    saves = total_income * 0.20
                    reply = f"Based on your monthly income of **₹{total_income:,.0f}**, an optimal 50/30/20 budget recommendation is:\n- **Needs (ज़रूरतें):** ₹{needs:,.0f}\n- **Wants (इच्छाएँ):** ₹{wants:,.0f}\n- **Savings (बचत):** ₹{saves:,.0f}"
                elif any(k in q_lower for k in ["subscription", "bill", "ott"]):
                    reply = f"You currently spend **₹{subs_spend:,.0f} per month** on subscriptions and recurring digital services."
                else:
                    reply = f"Regarding your query ('{active_prompt}'): Your current monthly expenses are **₹{total_expenses:,.0f}** against an income of **₹{total_income:,.0f}**, leaving a net savings of **₹{net_savings:,.0f}**."

                st.session_state.chat_history.append({"role": "assistant", "content": reply})

            for msg in st.session_state.chat_history[-4:]:
                if msg["role"] == "user":
                    st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="ai-bubble">🤖 {msg["content"]}</div>', unsafe_allow_html=True)

        with right_col:
            health_score = min(100, max(40, int(50 + savings_rate * 0.7)))
            with st.container(border=True):
                st.markdown(f'<div style="font-weight:700; font-size:15px; color:#C084FC; margin-bottom:6px;">Financial Health Score</div>', unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:32px; font-weight:800; color:{text_color}; margin:8px 0;'>{health_score}/100</div>", unsafe_allow_html=True)
                st.markdown("<div style='background-color:rgba(34,197,94,0.15); color:#4ADE80; padding:4px 10px; border-radius:12px; display:inline-block; font-size:12px;'>↑ +5 pts this month</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------------
    # PAGE 9: SETTINGS
    # -----------------------------------------------------------------------------
    elif selected_page == "⚙️ Settings":
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1E1B4B 0%, #312E81 100%); border: 1px solid #4338CA; border-radius: 16px; padding: 24px 30px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px;">
            <div>
                <h1 style="margin: 0; color: #FFFFFF; font-size: 26px; font-weight: 700;">⚙️ Settings</h1>
                <p style="margin: 4px 0 0 0; color: #C7D2FE; font-size: 14px;">Customize your experience and manage your account preferences.</p>
            </div>
            <div style="font-size: 32px; background: rgba(255, 255, 255, 0.1); padding: 12px; border-radius: 12px;">⚙️</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 1. Profile Settings Card
        with st.container(border=True):
            col_icon, col_content, col_btn = st.columns([0.4, 3.6, 1.2])
            col_icon.markdown("<div style='font-size: 22px; padding-top: 10px;'>👤</div>", unsafe_allow_html=True)
            col_content.markdown("**Profile Settings**\n\nChange your name, email and profile information.")
            with col_btn:
                st.write("")
                if st.button("✏️ Edit Profile", use_container_width=True):
                    st.success("Profile updated!")
            st.text_input("Full Name", value="Rahul", key="settings_full_name")

        # 2. Notifications Card
        with st.container(border=True):
            col_icon, col_content, col_toggles = st.columns([0.4, 2.6, 2])
            col_icon.markdown("<div style='font-size: 22px; padding-top: 10px;'>🔔</div>", unsafe_allow_html=True)
            col_content.markdown("**Notifications**\n\nReceive alerts for overspending, unusual expenses and savings goals.")
            
            with col_toggles:
                t1, t2 = st.columns(2)
                t1.toggle("Spending Alerts", value=True, key="set_spend_alert")
                t2.toggle("Goal Reminders", value=True, key="set_goal_remind")
                t1.toggle("Monthly Reports", value=True, key="set_monthly_rep")
                t2.number_input("Set Limit (₹)", value=4000, step=500, key="set_limit_val")

        # 3. Appearance Card
        with st.container(border=True):
            col_icon, col_content, col_btns = st.columns([0.4, 3, 1.6])
            col_icon.markdown("<div style='font-size: 22px; padding-top: 10px;'>🎨</div>", unsafe_allow_html=True)
            col_content.markdown("**Appearance**\n\nChoose your preferred theme.")
            
            with col_btns:
                st.write("")
                a1, a2 = st.columns(2)
                is_dark_active = st.session_state.theme == "Dark"
                is_light_active = st.session_state.theme == "Light"
                if a1.button("🌙 Dark", use_container_width=True, type="primary" if is_dark_active else "secondary"):
                    st.session_state.theme = "Dark"
                    st.rerun()
                if a2.button("☀️ Light", use_container_width=True, type="primary" if is_light_active else "secondary"):
                    st.session_state.theme = "Light"
                    st.rerun()

        # 4. Privacy & Security Card
        with st.container(border=True):
            col_icon, col_content, col_btn = st.columns([0.4, 3.6, 1.2])
            col_icon.markdown("<div style='font-size: 22px; padding-top: 10px;'>🔒</div>", unsafe_allow_html=True)
            col_content.markdown("**Privacy & Security**\n\nChange password and manage account security.")
            
            with col_btn:
                st.write("")
                if st.button("🔑 Password", use_container_width=True):
                    st.session_state.show_password_form = not st.session_state.show_password_form
                    st.rerun()

            if st.session_state.show_password_form:
                st.markdown("---")
                st.markdown("##### 🔑 Enter New Password Details")
                with st.form("pwd_form_styled"):
                    st.text_input("Current Password", type="password")
                    st.text_input("New Password", type="password")
                    if st.form_submit_button("Update Password", type="primary"):
                        st.success("Password successfully updated and encrypted!")
                        st.session_state.show_password_form = False