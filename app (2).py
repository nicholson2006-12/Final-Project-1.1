import re
from datetime import date
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="FIN 330 Stock & Portfolio Dashboard", page_icon="📈", layout="wide")

st.title("FIN 330 | Stock Trend & Portfolio Performance Dashboard")
st.caption("Technical analysis, portfolio performance, and SEC 10-K fundamental analysis")

# ----------------------------- Shared helpers -----------------------------
def extract_close(data: pd.DataFrame, ticker: str) -> pd.Series:
    """Return one clean Close series from yfinance output, including MultiIndex output."""
    if data is None or data.empty:
        raise ValueError(f"No price data returned for {ticker}. Check the ticker symbol.")
    if isinstance(data.columns, pd.MultiIndex):
        if ("Close", ticker) in data.columns:
            close = data[("Close", ticker)]
        elif ("Adj Close", ticker) in data.columns:
            close = data[("Adj Close", ticker)]
        else:
            close_candidates = [c for c in data.columns if c[0] in ("Close", "Adj Close")]
            if not close_candidates:
                raise ValueError("The downloaded data did not contain a Close column.")
            close = data[close_candidates[0]]
    else:
        col = "Close" if "Close" in data.columns else "Adj Close"
        if col not in data.columns:
            raise ValueError("The downloaded data did not contain a Close column.")
        close = data[col]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").dropna()
    close.name = ticker
    return close


def calculate_rsi(price: pd.Series, period: int = 14) -> pd.Series:
    """14-day RSI using Wilder's exponential smoothing."""
    delta = price.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)
    return rsi


def classify_trend(current, ma20, ma50):
    if current > ma20 > ma50:
        return "Strong Uptrend"
    if current < ma20 < ma50:
        return "Strong Downtrend"
    return "Mixed Trend"


def classify_rsi(value):
    if value > 70:
        return "Overbought"
    if value < 30:
        return "Oversold"
    return "Neutral"


def classify_volatility(value):
    if value > 0.40:
        return "High"
    if value > 0.25:
        return "Medium"
    return "Low"


def trading_recommendation(trend, rsi_label, volatility_label):
    """Transparent classroom heuristic; not a personalized investment recommendation."""
    score = 0
    score += 1 if trend == "Strong Uptrend" else (-1 if trend == "Strong Downtrend" else 0)
    score += 1 if rsi_label == "Oversold" else (-1 if rsi_label == "Overbought" else 0)
    score -= 1 if volatility_label == "High" else 0
    if score >= 2:
        return "Buy", score
    if score <= -2:
        return "Sell", score
    return "Hold", score


def money(value):
    return "N/A" if pd.isna(value) else f"${value:,.2f}"


def pct(value):
    return "N/A" if pd.isna(value) else f"{value:.2%}"


# ----------------------------- SEC EDGAR helpers -----------------------------
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_DATA_BASE = "https://data.sec.gov"


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_sec_ticker_map(user_agent: str):
    response = requests.get(
        SEC_TICKERS_URL,
        headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
        timeout=25,
    )
    response.raise_for_status()
    raw = response.json()
    rows = []
    for item in raw.values():
        rows.append({
            "ticker": str(item.get("ticker", "")).upper(),
            "cik": str(item.get("cik_str", "")).zfill(10),
            "company": item.get("title", ""),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_sec_submissions(cik: str, user_agent: str):
    url = f"{SEC_DATA_BASE}/submissions/CIK{cik}.json"
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=25)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_company_facts(cik: str, user_agent: str):
    url = f"{SEC_DATA_BASE}/api/xbrl/companyfacts/CIK{cik}.json"
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=35)
    response.raise_for_status()
    return response.json()


def latest_10k(submissions, cik):
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    matches = [i for i, form in enumerate(forms) if form == "10-K"]
    if not matches:
        return None
    i = matches[0]
    accession = recent["accessionNumber"][i]
    primary_doc = recent["primaryDocument"][i]
    accession_clean = accession.replace("-", "")
    filing_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession_clean}/{quote(primary_doc)}"
    return {
        "filing_date": recent.get("filingDate", [""])[i],
        "report_date": recent.get("reportDate", [""])[i],
        "accession": accession,
        "document": primary_doc,
        "url": filing_url,
    }


# Standard US-GAAP concepts. Several companies use different accepted tags,
# so the app checks alternatives and uses the first tag with usable annual facts.
CONCEPT_CANDIDATES = {
    "Revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "Net income": ["NetIncomeLoss", "ProfitLoss"],
    "Total assets": ["Assets"],
    "Total liabilities": ["Liabilities"],
    "Operating cash flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "Gross profit": ["GrossProfit"],
}


def get_fact_series(companyfacts, candidates, instant=False):
    facts = companyfacts.get("facts", {}).get("us-gaap", {})
    for tag in candidates:
        if tag not in facts:
            continue
        units = facts[tag].get("units", {})
        unit_name = "USD" if "USD" in units else next(iter(units), None)
        if unit_name is None:
            continue
        records = units[unit_name]
        frame = pd.DataFrame(records)
        if frame.empty or "val" not in frame.columns:
            continue
        if "form" in frame:
            frame = frame[frame["form"] == "10-K"]
        if "filed" in frame:
            frame = frame.sort_values("filed")
        # Prefer fiscal-year annual filings for duration concepts; for balance
        # sheet concepts, use annual 10-K facts and their period end dates.
        if not instant and "fp" in frame:
            frame = frame[frame["fp"].astype(str).eq("FY")]
        if not instant and "start" in frame and "end" in frame:
            duration = (pd.to_datetime(frame["end"], errors="coerce") -
                        pd.to_datetime(frame["start"], errors="coerce")).dt.days
            frame = frame[(duration >= 300) & (duration <= 400)]
        if frame.empty:
            continue
        frame["end"] = pd.to_datetime(frame["end"], errors="coerce")
        frame = frame.dropna(subset=["end"])
        # For duplicate year-end facts, keep the most recently filed observation.
        frame = frame.sort_values("filed").drop_duplicates(subset=["end"], keep="last")
        frame = frame.sort_values("end").tail(5)
        if not frame.empty:
            out = frame.set_index(frame["end"].dt.year)["val"].astype(float)
            out.name = tag
            return out
    return pd.Series(dtype=float)


def sec_fundamentals(companyfacts):
    result = {}
    for label, tags in CONCEPT_CANDIDATES.items():
        is_instant = label in ("Total assets", "Total liabilities")
        result[label] = get_fact_series(companyfacts, tags, instant=is_instant)
    if not any(not series.empty for series in result.values()):
        return pd.DataFrame()
    years = sorted(set().union(*[set(s.index) for s in result.values() if not s.empty]))
    table = pd.DataFrame(index=years)
    for label, series in result.items():
        if not series.empty:
            table[label] = series
    table.index.name = "Fiscal year"
    return table


# ----------------------------- Sidebar -----------------------------
st.sidebar.header("Dashboard settings")
st.sidebar.write("Use ticker symbols (for example, AAPL or MSFT).")
sec_email = st.sidebar.text_input(
    "SEC contact email (required for EDGAR requests)",
    value="",
    help="Enter your real email address. The SEC asks automated requests to identify the requester in the User-Agent header.",
)
sec_user_agent = f"FIN330StudentDashboard contact {sec_email.strip()}" if sec_email.strip() else ""
st.sidebar.caption("SEC EDGAR data is public. A contact email is used only in the request header.")

tab_stock, tab_portfolio, tab_sec, tab_method = st.tabs([
    "1. Individual Stock Analysis",
    "2. Portfolio Dashboard",
    "3. SEC 10-K Fundamentals",
    "4. Methodology & Interpretation",
])

# ----------------------------- Part 1: Individual stock analysis -----------------------------
with tab_stock:
    st.header("Individual Stock Analysis")
    st.write("Six months of daily closing prices, moving averages, RSI, and annualized volatility.")
    stock_ticker = st.text_input("Stock ticker", value="AAPL", key="stock_ticker").strip().upper()
    if st.button("Run stock analysis", key="run_stock"):
        st.session_state["run_stock_analysis"] = True

    if st.session_state.get("run_stock_analysis", False):
        try:
            with st.spinner(f"Downloading six months of {stock_ticker} data..."):
                raw = yf.download(stock_ticker, period="6mo", interval="1d",
                                  auto_adjust=True, progress=False, threads=False)
                close = extract_close(raw, stock_ticker)
            if len(close) < 50:
                st.warning("At least 50 daily observations are needed for the required moving averages.")
            else:
                analysis = pd.DataFrame({"Close": close})
                analysis["MA20"] = analysis["Close"].rolling(20).mean()
                analysis["MA50"] = analysis["Close"].rolling(50).mean()
                analysis["Daily Return"] = analysis["Close"].pct_change()
                analysis["RSI14"] = calculate_rsi(analysis["Close"], 14)
                analysis["Volatility20"] = analysis["Daily Return"].rolling(20).std() * np.sqrt(252)

                current = analysis["Close"].iloc[-1]
                ma20 = analysis["MA20"].iloc[-1]
                ma50 = analysis["MA50"].iloc[-1]
                rsi_now = analysis["RSI14"].iloc[-1]
                vol_now = analysis["Volatility20"].iloc[-1]
                trend = classify_trend(current, ma20, ma50)
                rsi_label = classify_rsi(rsi_now)
                vol_label = classify_volatility(vol_now)
                recommendation, score = trading_recommendation(trend, rsi_label, vol_label)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Current price", money(current))
                c2.metric("20-day MA", money(ma20))
                c3.metric("50-day MA", money(ma50))
                c4.metric("14-day RSI", f"{rsi_now:.2f}" if pd.notna(rsi_now) else "N/A")

                c5, c6, c7 = st.columns(3)
                c5.metric("20-day annualized volatility", pct(vol_now))
                c6.metric("Trend classification", trend)
                c7.metric("Volatility classification", vol_label)

                st.subheader("Closing Price & Moving Averages")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["Close"], name="Closing Price"))
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["MA20"], name="20-day MA"))
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["MA50"], name="50-day MA"))
                fig.update_layout(height=470, xaxis_title="Date", yaxis_title="Adjusted closing price ($)",
                                  hovermode="x unified", legend_title="Series")
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("RSI Momentum")
                rfig = go.Figure()
                rfig.add_trace(go.Scatter(x=analysis.index, y=analysis["RSI14"], name="RSI (14)"))
                rfig.add_hline(y=70, line_dash="dash", annotation_text="Overbought: 70")
                rfig.add_hline(y=30, line_dash="dash", annotation_text="Oversold: 30")
                rfig.update_layout(height=300, yaxis=dict(range=[0, 100]), xaxis_title="Date", yaxis_title="RSI")
                st.plotly_chart(rfig, use_container_width=True)

                st.subheader("Trading Recommendation")
                st.markdown(f"**{recommendation}** (indicator score: {score})")
                st.write(
                    f"The stock is classified as a **{trend.lower()}**. Its RSI is **{rsi_now:.2f}**, "
                    f"which is **{rsi_label.lower()}**. Its 20-day annualized volatility is "
                    f"**{pct(vol_now)}**, classified as **{vol_label.lower()} risk**. "
                    f"Using the project's simple indicator score, the resulting signal is **{recommendation}**."
                )
                st.caption(
                    "Classroom rule: +1 for strong uptrend, -1 for strong downtrend, +1 for oversold RSI, "
                    "-1 for overbought RSI, and -1 for high volatility. Score ≥ 2 = Buy; score ≤ -2 = Sell; "
                    "otherwise Hold. This is a simplified educational rule, not investment advice."
                )
                with st.expander("View prepared daily data"):
                    st.dataframe(analysis.tail(30), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not complete the stock analysis: {exc}")

# ----------------------------- Part 2: Portfolio dashboard -----------------------------
with tab_portfolio:
    st.header("Five-Stock Portfolio Performance")
    st.write("Enter five tickers and portfolio weights. Weights must total exactly 100%.")
    default_tickers = ["WMT", "NKE", "RKLB", "SOFI", "MCD"]
    cols = st.columns(5)
    tickers = []
    weights = []
    for i, col in enumerate(cols):
        with col:
            tickers.append(st.text_input(f"Stock {i+1}", value=default_tickers[i], key=f"pticker{i}").strip().upper())
            weights.append(st.number_input(f"Weight {i+1} (%)", min_value=0.0, max_value=100.0,
                                           value=20.0, step=1.0, key=f"pweight{i}"))
    benchmark = st.text_input("Benchmark ETF", value="SPY", key="benchmark").strip().upper()
    risk_free = st.number_input("Annual risk-free rate (%) for Sharpe ratio",
                                min_value=0.0, max_value=20.0, value=0.0, step=0.25) / 100
    weight_total = sum(weights)
    st.write(f"**Total portfolio weight: {weight_total:.2f}%**")
    if abs(weight_total - 100) > 0.01:
        st.warning("Adjust the five weights so they total 100% before running the dashboard.")
    if st.button("Run portfolio dashboard", key="run_portfolio"):
        st.session_state["run_portfolio_analysis"] = True

    if st.session_state.get("run_portfolio_analysis", False):
        if len(set(tickers)) != 5 or any(not t for t in tickers):
            st.error("Enter five different, valid ticker symbols.")
        elif abs(weight_total - 100) > 0.01:
            st.error("Portfolio weights must add up to 100%.")
        else:
            try:
                symbols = list(dict.fromkeys(tickers + [benchmark]))
                with st.spinner("Downloading one year of daily adjusted closing prices..."):
                    raw = yf.download(symbols, period="1y", interval="1d", auto_adjust=True,
                                      progress=False, threads=False)
                    prices = pd.DataFrame({symbol: extract_close(raw, symbol) for symbol in symbols})
                    prices = prices.dropna(how="any")
                if prices.empty or len(prices) < 2:
                    raise ValueError("Not enough overlapping daily price observations were returned.")
                daily = prices.pct_change().dropna()
                weight_map = {tickers[i]: weights[i] / 100 for i in range(5)}
                portfolio_daily = sum(daily[t] * weight_map[t] for t in tickers)
                benchmark_daily = daily[benchmark]
                portfolio_growth = (1 + portfolio_daily).cumprod()
                benchmark_growth = (1 + benchmark_daily).cumprod()
                portfolio_total = portfolio_growth.iloc[-1] - 1
                benchmark_total = benchmark_growth.iloc[-1] - 1
                relative = portfolio_total - benchmark_total
                portfolio_vol = portfolio_daily.std() * np.sqrt(252)
                benchmark_vol = benchmark_daily.std() * np.sqrt(252)
                portfolio_sharpe = ((portfolio_daily.mean() * 252) - risk_free) / portfolio_vol if portfolio_vol else np.nan
                benchmark_sharpe = ((benchmark_daily.mean() * 252) - risk_free) / benchmark_vol if benchmark_vol else np.nan

                a, b, c, d = st.columns(4)
                a.metric("Portfolio total return", pct(portfolio_total))
                b.metric(f"{benchmark} total return", pct(benchmark_total))
                c.metric("Relative performance", pct(relative), delta=pct(relative))
                d.metric("Portfolio Sharpe ratio", f"{portfolio_sharpe:.2f}" if pd.notna(portfolio_sharpe) else "N/A")

                e, f = st.columns(2)
                e.metric("Portfolio annualized volatility", pct(portfolio_vol))
                f.metric(f"{benchmark} annualized volatility", pct(benchmark_vol))

                st.subheader("Growth of $1 (Daily Total Returns)")
                growth_fig = go.Figure()
                growth_fig.add_trace(go.Scatter(x=portfolio_growth.index, y=portfolio_growth,
                                                name="Portfolio"))
                growth_fig.add_trace(go.Scatter(x=benchmark_growth.index, y=benchmark_growth,
                                                name=benchmark))
                growth_fig.update_layout(height=430, yaxis_title="Growth of $1",
                                         xaxis_title="Date", hovermode="x unified")
                st.plotly_chart(growth_fig, use_container_width=True)

                stock_total = (1 + daily[tickers]).prod() - 1
                stock_table = pd.DataFrame({
                    "Ticker": tickers,
                    "Weight": [f"{weight_map[t]:.1%}" for t in tickers],
                    "Total return": [stock_total[t] for t in tickers],
                    "Annualized volatility": [daily[t].std() * np.sqrt(252) for t in tickers],
                })
                st.subheader("Individual Stock Performance")
                st.dataframe(stock_table.style.format({"Total return": "{:.2%}",
                                                       "Annualized volatility": "{:.2%}"}),
                             use_container_width=True)

                st.subheader("Portfolio vs. Benchmark Interpretation")
                relative_text = "outperformed" if relative > 0 else "underperformed" if relative < 0 else "matched"
                risk_text = "more volatile" if portfolio_vol > benchmark_vol else "less volatile" if portfolio_vol < benchmark_vol else "equally volatile"
                sharpe_text = "positive" if portfolio_sharpe > 0 else "negative" if portfolio_sharpe < 0 else "approximately zero"
                st.write(
                    f"Over the one-year measurement period, the portfolio **{relative_text} {benchmark}** "
                    f"by **{pct(abs(relative))}** on a simple difference in cumulative returns. "
                    f"The portfolio's annualized volatility was **{pct(portfolio_vol)}**, compared with "
                    f"**{pct(benchmark_vol)}** for {benchmark}; therefore, it was **{risk_text}** than the benchmark. "
                    f"The portfolio Sharpe ratio was **{portfolio_sharpe:.2f}**, which is {sharpe_text}. "
                    f"A higher Sharpe ratio indicates more return per unit of measured volatility, although it "
                    f"does not guarantee future performance."
                )
                with st.expander("Daily return data"):
                    st.dataframe(daily.tail(30), use_container_width=True)
            except Exception as exc:
                st.error(f"Could not complete the portfolio analysis: {exc}")

# ----------------------------- Part 3: SEC 10-K fundamentals -----------------------------
with tab_sec:
    st.header("SEC EDGAR | Annual 10-K Fundamentals")
    st.write(
        "Look up a public company, identify its latest 10-K filing, and review selected annual "
        "financial statement facts extracted from SEC XBRL data."
    )
    sec_ticker = st.text_input("Company ticker for SEC lookup", value="AAPL", key="sec_ticker").strip().upper()
    if not sec_user_agent:
        st.info("Enter your real contact email in the sidebar to enable SEC EDGAR requests.")
    if st.button("Fetch SEC 10-K data", key="fetch_sec") and sec_user_agent:
        st.session_state["fetch_sec_data"] = True

    if st.session_state.get("fetch_sec_data", False) and sec_user_agent:
        try:
            with st.spinner("Retrieving company identity, filing history, and XBRL facts from SEC EDGAR..."):
                ticker_map = load_sec_ticker_map(sec_user_agent)
                match = ticker_map[ticker_map["ticker"] == sec_ticker]
                if match.empty:
                    raise ValueError(f"Ticker {sec_ticker} was not found in the SEC company ticker list.")
                cik = match.iloc[0]["cik"]
                company_name = match.iloc[0]["company"]
                submissions = load_sec_submissions(cik, sec_user_agent)
                facts = load_company_facts(cik, sec_user_agent)
                filing = latest_10k(submissions, cik)
                fundamentals = sec_fundamentals(facts)

            st.subheader(company_name)
            st.caption(f"Ticker: {sec_ticker} | SEC CIK: {cik}")
            if filing:
                f1, f2 = st.columns(2)
                f1.metric("Latest 10-K filing date", filing["filing_date"])
                f2.metric("Fiscal period end", filing["report_date"])
                st.markdown(f"[Open the company's latest 10-K filing on SEC.gov]({filing['url']})")
            else:
                st.warning("No 10-K filing was found in the recent SEC submissions history.")

            if fundamentals.empty:
                st.warning("The SEC XBRL companyfacts response did not contain the selected standard financial tags.")
            else:
                st.subheader("Selected Annual Financial Statement Facts")
                st.caption("Values are reported in USD where available. Company fiscal years may not match calendar years.")
                display = fundamentals.copy()
                st.dataframe(display.style.format("${:,.0f}"), use_container_width=True)
                for metric in ["Revenue", "Net income", "Operating cash flow"]:
                    if metric in fundamentals.columns:
                        series = fundamentals[metric].dropna()
                        if not series.empty:
                            st.subheader(f"{metric} trend")
                            fig = go.Figure()
                            fig.add_trace(go.Bar(x=series.index.astype(str), y=series.values, name=metric))
                            fig.update_layout(height=320, xaxis_title="Fiscal year", yaxis_title="USD")
                            st.plotly_chart(fig, use_container_width=True)

                if {"Revenue", "Net income"}.issubset(fundamentals.columns):
                    margin = fundamentals["Net income"] / fundamentals["Revenue"]
                    st.subheader("Net Profit Margin (Net Income ÷ Revenue)")
                    st.dataframe(pd.DataFrame({"Net profit margin": margin}).style.format("{:.2%}"),
                                 use_container_width=True)
                st.info(
                    "Interpretation tip: look for consistent revenue growth, positive and improving net income, "
                    "cash flow that supports reported earnings, and manageable liabilities relative to assets. "
                    "Read the full 10-K for management discussion, risk factors, accounting policies, and context "
                    "that cannot be captured by a few standardized XBRL tags."
                )
        except requests.HTTPError as exc:
            st.error(f"SEC request failed: {exc}. Check your email/User-Agent and try again later.")
        except Exception as exc:
            st.error(f"Could not retrieve SEC data: {exc}")

# ----------------------------- Part 4: Methodology -----------------------------
with tab_method:
    st.header("Methodology & Presentation Notes")
    st.subheader("Individual stock analysis")
    st.markdown("""
    - **Price data:** six months of daily adjusted closing prices from Yahoo Finance.
    - **Moving averages:** 20-day and 50-day rolling averages.
    - **Trend:** Strong Uptrend when Current Price > MA20 > MA50; Strong Downtrend when Current Price < MA20 < MA50; Mixed Trend otherwise.
    - **RSI:** 14-day Relative Strength Index using Wilder smoothing; above 70 = overbought, below 30 = oversold, otherwise neutral.
    - **Volatility:** standard deviation of the latest 20 daily returns multiplied by √252; above 40% = high, above 25% through 40% = medium, otherwise low.
    - **Recommendation:** transparent classroom scoring rule shown below the result. It is a simplified signal, not investment advice.
    """)
    st.subheader("Portfolio calculations")
    st.markdown("""
    - **Daily stock return:** today's adjusted close ÷ prior trading day's adjusted close − 1.
    - **Daily portfolio return:** weighted sum of the five stock daily returns, with weights totaling 100%.
    - **Total return:** product of (1 + daily return) over the measurement period − 1.
    - **Annualized volatility:** standard deviation of daily returns × √252.
    - **Sharpe ratio:** (annualized average daily return − annual risk-free rate) ÷ annualized volatility.
    - **Relative performance:** portfolio cumulative return minus benchmark cumulative return, expressed in percentage points.
    """)
    st.subheader("SEC 10-K data")
    st.markdown("""
    - Company ticker symbols are matched to SEC Central Index Key (CIK) identifiers.
    - Filing dates and primary document links come from the SEC submissions API.
    - Selected standardized financial statement facts come from the SEC XBRL companyfacts API.
    - SEC data availability and tagging can vary by company. The dashboard is a screening aid, not a replacement for reading the complete filing.
    """)
    st.subheader("Important limitations")
    st.warning(
        "Historical returns and indicators are backward-looking. The app is an educational FIN 330 project, "
        "not a guarantee of future performance or personalized investment advice. SEC XBRL tags may differ "
        "across issuers, and some company-specific disclosures may not appear in the standardized facts."
    )
    st.markdown("**Suggested live demonstration:** analyze one stock, explain its moving averages/RSI/volatility, "
                "change portfolio weights while keeping the total at 100%, compare the portfolio with SPY, "
                "then open the latest 10-K and discuss revenue, net income, and operating cash flow.")
