# FIN 330 Stock Trend & Portfolio Performance Dashboard

This project is a Streamlit application for the FIN 330 final project. It includes the rubric-required stock analysis and five-stock portfolio dashboard, plus a supplemental SEC EDGAR 10-K fundamentals section.

## Project files

- `app.py` — complete Streamlit application
- `requirements.txt` — Python dependencies
- `README.md` — setup and deployment instructions

## Run locally

1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Open a terminal in the project folder.
4. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Deploy with GitHub and Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md`.
3. Sign in to Streamlit Community Cloud with GitHub.
4. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
5. Deploy.

## SEC EDGAR setup

The SEC's public submissions and XBRL company-facts APIs do not require an API key. The app asks for a real contact email in the sidebar and sends it as part of the SEC request `User-Agent` header. This identifies the automated requester as requested by SEC guidance. Do not use a fake email address.

The SEC section:
- Matches a ticker to the SEC CIK list.
- Finds the latest 10-K in the company's recent filing history.
- Links directly to the filing document on SEC.gov.
- Displays selected standardized XBRL facts for revenue, net income, assets, liabilities, operating cash flow, and gross profit where available.

Some issuers use different XBRL tags or reporting practices. Missing facts are not necessarily zero; read the full 10-K for context.

## Rubric coverage

### Part 1 — Individual Stock Analysis
- Six months of daily adjusted closing prices using `yfinance`
- Current price, 20-day MA, and 50-day MA
- Required strong-uptrend / strong-downtrend / mixed-trend rules
- 14-day RSI with overbought / oversold / neutral classification
- 20-day annualized volatility with high / medium / low classification
- Explicit Buy / Sell / Hold classroom scoring rule and written interpretation
- Interactive charts and prepared data table

### Part 2 — Portfolio Performance Dashboard
- Five editable ticker symbols and five editable weights
- Weight total validation (must equal 100%)
- Editable benchmark ETF (default: SPY)
- One year of daily adjusted closing prices
- Individual stock and portfolio daily returns
- Portfolio and benchmark total returns and relative performance
- Annualized portfolio and benchmark volatility
- Portfolio and benchmark Sharpe ratios
- Growth-of-$1 chart, individual stock table, and written interpretation

### Supplemental SEC 10-K Fundamentals
- Latest 10-K filing date and filing link
- Selected annual XBRL financial statement facts
- Revenue, net income, assets, liabilities, operating cash flow, and gross profit where available
- Net profit margin calculation where revenue and net income are available

## Methodology notes

- Annualized volatility uses daily-return standard deviation multiplied by `sqrt(252)`.
- Sharpe ratio uses annualized average daily return less the annual risk-free rate, divided by annualized volatility.
- The portfolio is rebalanced mathematically to the entered target weights each day (constant-weight daily portfolio return calculation). This is a common classroom approximation and should be stated during the presentation.
- The Buy / Sell / Hold rule is a transparent educational heuristic. It is not a professional investment recommendation.

## Suggested class demonstration

1. Analyze a ticker such as AAPL.
2. Explain the moving-average relationship and trend label.
3. Explain RSI and annualized volatility classifications.
4. Show the scoring rule behind Buy / Sell / Hold.
5. Enter five stocks and weights totaling 100%.
6. Compare portfolio return and volatility with SPY.
7. Open the SEC 10-K tab, retrieve the latest annual filing, and interpret the financial trends.

## Data sources

- Yahoo Finance data via `yfinance`
- SEC EDGAR submissions and XBRL company-facts APIs

This project is for educational use. Historical data and indicators do not predict future results.
