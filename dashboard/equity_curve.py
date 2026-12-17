"""
Equity curve generator from portfolio snapshots.

Fetches daily prices and calculates portfolio value over time.
"""

import requests
from datetime import datetime, timedelta
import json
import statistics
import math
from scipy import stats


# Portfolio snapshots from user's trade history
SNAPSHOTS = [
    {
        "date": "2026-01-13",
        "cash": 20.41,
        "holdings": {
            "COP": 34.34519536,
            "UNP": 14.34826541,
            "INTC": 92.55121043,
            "V": 9.978175469,
            "MU": 14.0873259,
            "NVDA": 19.49468686,
            "NOW": 24.67174926,
            "MRK": 35.15194063,
            "JNJ": 17.17866566,
            "AMAT": 13.9809437,
        },
    },
    {
        "date": "2026-02-12",
        "cash": 331.46,
        "holdings": {
            "JNJ": 16.97135319,
            "NVDA": 20.59586954,
            "COP": 37.739719,
            "MRK": 36.81676863,
            "GILD": 23.95555844,
            "UNP": 15.5734254,
            "BA": 15.59659924,
            "AMAT": 14.2087082,
            "INTC": 100.7714818,
            "MU": 16.03561655,
        },
    },
    {
        "date": "2026-03-09",
        "cash": 0,
        "holdings": {
            "INTC": 91.74384758,
            "BA": 14.54956653,
            "GILD": 22.63660581,
            "UNP": 14.73387233,
            "NVDA": 19.81748535,
            "COP": 36.15013845,
            "BMY": 59.04936015,
            "MRK": 35.92418012,
            "MA": 7.013938701,
            "JNJ": 17.0815653,
        },
    },
    {
        "date": "2026-04-06",
        "cash": 19.74,
        "holdings": {
            "COP": 36.11937237,
            "NVDA": 19.96394772,
            "NOW": 35.1879109,
            "BMY": 60.17949144,
            "MRK": 36.35543075,
            "GILD": 23.75531567,
            "JNJ": 17.12399811,
            "MU": 9.741582672,
            "UNP": 15.3199361,
            "INTC": 97.24794919,
        },
    },
    {
        "date": "2026-05-11",
        "cash": 0,
        "capital_injection": 9750,  # Box spread leverage
        "holdings": {
            "ABBV": 26.00954208,
            "CRM": 30.16896398,
            "V": 17.03086845,
            "MO": 80.07033998,
            "NVDA": 25,
            "MCD": 20.01096091,
            "CVX": 30,
            "JNJ": 25,
            "MU": 7,
            "INTC": 44,
        },
    },
    {
        "date": "2026-06-08",
        "cash": 270,
        "holdings": {
            "NVDA": 26,
            "V": 17,
            "INTC": 51,
            "MCD": 20,
            "ORCL": 26,
            "MU": 6,
            "ABBV": 25,
            "CVX": 30,
            "MSFT": 14,
            "MO": 80,
        },
    },
    {
        "date": "2026-07-06",
        "cash": 220.46,
        # Avg PX (cost basis) for reference — not used by the equity-curve math:
        # KLAC 245.32, JNJ 258.87, NVDA 186.98, MU 373.04, INTC 47.64,
        # CVX 183.42, V 319.42, ABBV 203.31, MO 68.24, MCD 273.70
        "holdings": {
            "KLAC": 22,
            "JNJ": 21,
            "NVDA": 28,
            "MU": 5.5,
            "INTC": 44,
            "CVX": 33,
            "V": 16,
            "ABBV": 22,
            "MO": 80,
            "MCD": 20,
        },
    },
    {
        "date": "2026-08-12",
        "cash": 14.47,
        # Avg PX (cost basis) for reference — not used by the equity-curve math:
        # UNP 292.92, CEG 279.92, INTC 58.77, KLAC 239.66, V 319.42,
        # AMZN 272.42, BAC 64.04, MSFT 498.43, MU 417.54, NVDA 186.98
        "holdings": {
            "UNP": 18,
            "CEG": 19,
            "INTC": 53,
            "KLAC": 26,
            "V": 15,
            "AMZN": 20,
            "BAC": 85,
            "MSFT": 11,
            "MU": 6,
            "NVDA": 25,
        },
    },
    {
        "date": "2026-09-08",
        "cash": 148.29,
        # Avg PX (cost basis) for reference — not used by the equity-curve math:
        # NVDA 188.19, MU 417.54, KLAC 232.90, V 319.42, MSFT 492.03,
        # UNP 292.78, BAC 64.04, HCA 405.93, ADP 270.22, JNJ 269.02
        "holdings": {
            "NVDA": 24,
            "MU": 5.3,
            "KLAC": 30,
            "V": 15,
            "MSFT": 11,
            "UNP": 19,
            "BAC": 85,
            "HCA": 13,
            "ADP": 20,
            "JNJ": 20,
        },
    },
    {
        "date": "2026-10-05",
        "cash": -19.82,
        # Avg PX (cost basis) for reference — not used by the equity-curve math:
        # KLAC 232.90, MSFT 492.03, PH 962.07, NVDA 188.66, V 319.42,
        # DE 687.04, UNP 291.96, CEG 265.83, MU 423.41, HCA 405.93
        "holdings": {
            "KLAC": 26,
            "MSFT": 10,
            "PH": 5.5,
            "NVDA": 23,
            "V": 15,
            "DE": 8,
            "UNP": 20,
            "CEG": 21,
            "MU": 5.3,
            "HCA": 13,
        },
    },
    {
        "date": "2026-11-16",
        "cash": 3.25,
        # Avg PX (cost basis) for reference — not used by the equity-curve math:
        # MU 498.43, HON 221.82, V 319.42, UNP 291.96, INTU 345.42,
        # MSFT 492.03, COF 194.61, NVDA 180.30, CEG 265.83, ACN 251.71
        "holdings": {
            "MU": 7,
            "HON": 23,
            "V": 12,
            "UNP": 17,
            "INTU": 15,
            "MSFT": 10,
            "COF": 27,
            "NVDA": 33,
            "CEG": 19,
            "ACN": 21,
        },
    },
    {
        # All positions liquidated in the Dec 16 US session.
        # Sale prices: NVDA 33@121.60, MSFT 10@422.60, HON 23@215.60,
        # MU 7@786.00, COF 27@163.60, UNP 17@277.00, INTU 15@267.00,
        # ACN 21@221.00, V 12@416.00, CEG 19@246.00 (proceeds $46,137.80)
        "date": "2026-12-16",
        "cash": 46180.00,
        "holdings": {},
    },
    {
        # After liquidation ($46,180 cash): box spread repaid ($10,000),
        # one of six members paid out ($6,030). New positions not yet filled.
        "date": "2026-12-17",
        "cash": 30150.00,
        "holdings": {},
    },
]

# Total capital injections (for accurate return calculation)
CAPITAL_INJECTIONS = [
    {"date": "2026-05-11", "amount": 9750},  # Box spread leverage
]

# Outstanding liabilities, subtracted from gross portfolio value to give NLV
LIABILITIES = [
    {"date": "2026-05-11", "amount": 9750},  # Box spread loan
    # Repaid at expiry. $10,000 was paid; the $250 over the amount borrowed is
    # interest and shows up as a cost through the lower cash balance.
    {"date": "2026-12-17", "amount": -9750},
]

# Money members take out of (negative: put into) the fund. Excluded from returns.
WITHDRAWALS = [
    {"date": "2026-12-17", "amount": 6030.00},  # Sixth member's one-sixth share
]


def time_weighted_values(dates: list, nlv: list, withdrawals: list) -> list:
    """
    Value of the starting capital grown at the fund's daily returns.

    A withdrawal is added back on the day it leaves, so it is not read as a loss.
    Matches `nlv` exactly until the first withdrawal.
    """
    values = list(nlv[:1])
    for i in range(1, len(nlv)):
        flow = sum(w["amount"] for w in withdrawals
                   if dates[i - 1] < w["date"] <= dates[i])
        growth = (nlv[i] + flow) / nlv[i - 1] if nlv[i - 1] else 1.0
        values.append(values[-1] * growth)
    return values


def fetch_daily_prices(ticker: str, start_date: str, end_date: str) -> dict:
    """
    Fetch daily closing prices from Yahoo Finance.

    Returns dict mapping date string (YYYY-MM-DD) to closing price.
    """
    # Convert dates to timestamps
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

    period1 = int(start_dt.timestamp())
    period2 = int(end_dt.timestamp())

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {
        "period1": period1,
        "period2": period2,
        "interval": "1d",
        "events": "history",
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        result = data.get("chart", {}).get("result", [{}])[0]
        timestamps = result.get("timestamp", [])
        closes = result.get("indicators", {}).get("quote", [{}])[0].get("close", [])

        prices = {}
        for ts, close in zip(timestamps, closes):
            if close is not None:
                date_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
                prices[date_str] = close

        return prices
    except Exception as e:
        print(f"  Failed to fetch {ticker}: {e}")
        return {}


def fetch_spy_prices(start_date: str, end_date: str) -> dict:
    """Fetch SPY prices for benchmark comparison."""
    return fetch_daily_prices("SPY", start_date, end_date)


def latest_snapshot() -> dict:
    """Most recent portfolio snapshot (the current live book)."""
    return SNAPSHOTS[-1] if SNAPSHOTS else {}


def fetch_latest_price(ticker: str) -> float:
    """Latest available daily close for a ticker (NaN if unavailable)."""
    end = datetime.now()
    start = end - timedelta(days=10)
    px = fetch_daily_prices(
        ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    )
    if not px:
        return float("nan")
    return px[max(px.keys())]


def compute_rebalance_trades(
    current_shares: dict,
    cash: float,
    target_weights: dict,
    prices: dict,
    hold_threshold: float = 1.0,
) -> dict:
    """
    Trades needed to rebalance the current book into target weights.

    Assumes no intra-month trading: `current_shares` is the live book drifted by
    price since the last rebalance. Rebalances the *gross* book value (holdings
    market value + cash) so gross exposure is preserved — since target weights
    sum to ~1, this fully reinvests idle cash and drives cash toward zero.

    Parameters
    ----------
    current_shares : {ticker: shares} held now
    cash           : uninvested cash in the book
    target_weights : {ticker: weight} desired (should sum to ~1.0)
    prices         : {ticker: latest_price}
    hold_threshold : |trade $| below this is treated as HOLD (no action)

    Returns
    -------
    dict with keys:
      total_value : gross book value used for sizing
      trades      : list of per-ticker dicts (ticker, action, cur_shares,
                    cur_value, target_weight, target_value, target_shares,
                    delta_shares, delta_value, price). action is one of
                    OPEN (new position), GROW (add to existing), TRIM (reduce),
                    CLOSE (exit fully), HOLD (no change), N/A (no price).
      summary     : {buy_value, sell_value, cash_before, cash_after,
                     n_buy, n_sell, n_close, unpriceable}
    """
    def _px(t):
        p = prices.get(t)
        if p is None or (isinstance(p, float) and math.isnan(p)) or p <= 0:
            return None
        return float(p)

    universe = sorted(set(current_shares) | set(target_weights))
    unpriceable = [t for t in universe if _px(t) is None]

    # Gross book value = investable cash + market value of priced holdings
    total_value = float(cash)
    for t, sh in current_shares.items():
        p = _px(t)
        if p is not None:
            total_value += sh * p

    trades = []
    buy_value = sell_value = 0.0
    n_buy = n_sell = n_close = 0

    for t in universe:
        p = _px(t)
        cur = float(current_shares.get(t, 0.0))
        tw = float(target_weights.get(t, 0.0))

        if p is None:
            trades.append({
                "ticker": t, "action": "N/A", "cur_shares": cur,
                "cur_value": float("nan"), "target_weight": tw,
                "target_value": float("nan"), "target_shares": float("nan"),
                "delta_shares": float("nan"), "delta_value": float("nan"),
                "price": float("nan"),
            })
            continue

        cur_value = cur * p
        target_value = tw * total_value
        target_shares = target_value / p
        delta_shares = target_shares - cur
        delta_value = delta_shares * p

        if tw == 0.0 and cur > 0:
            action = "CLOSE"          # exit an existing position entirely
            n_close += 1
            sell_value += -delta_value
        elif delta_value > hold_threshold:
            action = "OPEN" if cur == 0 else "GROW"  # new vs. add to existing
            n_buy += 1
            buy_value += delta_value
        elif delta_value < -hold_threshold:
            action = "TRIM"           # reduce an existing position
            n_sell += 1
            sell_value += -delta_value
        else:
            action = "HOLD"

        trades.append({
            "ticker": t, "action": action, "cur_shares": cur,
            "cur_value": cur_value, "target_weight": tw,
            "target_value": target_value, "target_shares": target_shares,
            "delta_shares": delta_shares, "delta_value": delta_value, "price": p,
        })

    # Sort for display: actionable orders first (by trade size), then HOLD, N/A
    order = {"OPEN": 0, "GROW": 1, "TRIM": 2, "CLOSE": 3, "HOLD": 4, "N/A": 5}
    trades.sort(key=lambda r: (order.get(r["action"], 5),
                               -abs(r["delta_value"]) if r["delta_value"] == r["delta_value"] else 0))

    return {
        "total_value": total_value,
        "trades": trades,
        "summary": {
            "buy_value": buy_value,
            "sell_value": sell_value,
            "cash_before": float(cash),
            "cash_after": float(cash) + sell_value - buy_value,
            "n_buy": n_buy,
            "n_sell": n_sell,
            "n_close": n_close,
            "unpriceable": unpriceable,
        },
    }


def generate_equity_curve() -> dict:
    """
    Generate equity curve data from portfolio snapshots.

    Returns dict with:
        - dates: list of date strings
        - portfolio_values: starting value grown at time-weighted returns
          (unaffected by member withdrawals)
        - final_value: actual net value of the fund today
        - spy_values: list of SPY values (normalized to same starting value)
        - returns: cumulative return percentage (adjusted for capital injections)
        - spy_returns: SPY cumulative return percentage
        - capital_injections: total capital added after start
    """
    start_date = SNAPSHOTS[0]["date"]
    end_date = datetime.now().strftime("%Y-%m-%d")

    # Get all unique tickers
    all_tickers = set()
    for snapshot in SNAPSHOTS:
        all_tickers.update(snapshot["holdings"].keys())

    print(f"Fetching prices for {len(all_tickers)} tickers...")

    # Fetch prices for all tickers
    ticker_prices = {}
    for ticker in all_tickers:
        print(f"  Fetching {ticker}...")
        ticker_prices[ticker] = fetch_daily_prices(ticker, start_date, end_date)

    # Fetch SPY for benchmark
    print("  Fetching SPY...")
    spy_prices = fetch_spy_prices(start_date, end_date)

    # Get all trading dates (from SPY)
    all_dates = sorted(spy_prices.keys())

    if not all_dates:
        print("No price data available")
        return {"dates": [], "portfolio_values": [], "spy_values": [], "returns": 0, "spy_returns": 0}

    # Calculate daily portfolio values
    portfolio_values = []
    current_snapshot_idx = 0

    for date in all_dates:
        # Check if we need to move to next snapshot
        while (current_snapshot_idx < len(SNAPSHOTS) - 1 and
               date >= SNAPSHOTS[current_snapshot_idx + 1]["date"]):
            current_snapshot_idx += 1

        snapshot = SNAPSHOTS[current_snapshot_idx]

        # Calculate portfolio value for this day
        daily_value = snapshot.get("cash", 0)
        for ticker, shares in snapshot["holdings"].items():
            if ticker in ticker_prices and date in ticker_prices[ticker]:
                daily_value += shares * ticker_prices[ticker][date]
            elif ticker in ticker_prices:
                # Use most recent available price
                available_dates = [d for d in ticker_prices[ticker].keys() if d <= date]
                if available_dates:
                    latest_date = max(available_dates)
                    daily_value += shares * ticker_prices[ticker][latest_date]

        portfolio_values.append(round(daily_value, 2))

    # Subtract cumulative liabilities to get NLV (Net Liquidation Value)
    sorted_liabs = sorted(LIABILITIES, key=lambda l: l["date"])
    cumulative_liab = 0
    liab_idx = 0
    nlv_values = []
    for i, date in enumerate(all_dates):
        while liab_idx < len(sorted_liabs) and sorted_liabs[liab_idx]["date"] <= date:
            cumulative_liab += sorted_liabs[liab_idx]["amount"]
            liab_idx += 1
        nlv_values.append(round(portfolio_values[i] - cumulative_liab, 2))
    current_nlv = nlv_values[-1] if nlv_values else 0
    # Everything below (returns, drawdown, Sharpe, tests) measures performance
    portfolio_values = [
        round(v, 2)
        for v in time_weighted_values(all_dates, nlv_values, WITHDRAWALS)
    ]

    # Calculate total capital injections
    total_injections = sum(inj["amount"] for inj in CAPITAL_INJECTIONS)

    # Normalize SPY to same starting value
    initial_portfolio_value = portfolio_values[0] if portfolio_values else 0
    initial_spy_price = spy_prices.get(all_dates[0], 1)
    spy_multiplier = initial_portfolio_value / initial_spy_price if initial_spy_price else 1

    spy_values = [round(spy_prices.get(date, 0) * spy_multiplier, 2) for date in all_dates]

    # Loans are netted out and withdrawals added back, so this is pure performance
    final_portfolio = portfolio_values[-1] if portfolio_values else 0
    final_spy = spy_values[-1] if spy_values else 0

    portfolio_return = ((final_portfolio / initial_portfolio_value) - 1) * 100 if initial_portfolio_value else 0
    spy_return = ((final_spy / initial_portfolio_value) - 1) * 100 if initial_portfolio_value else 0

    # ── Calculate monitoring metrics ──────────────────────────────────────────

    # Monthly returns (end-of-month NLV deltas)
    monthly_returns = []
    monthly_dates = []
    monthly_spy_returns = []

    prev_value = portfolio_values[0]
    prev_spy_value = spy_values[0]
    prev_month = all_dates[0][:7]

    for i, date in enumerate(all_dates):
        curr_month = date[:7]
        if curr_month != prev_month:
            monthly_ret = ((portfolio_values[i - 1] / prev_value) - 1) * 100 if prev_value else 0
            monthly_returns.append(monthly_ret)
            monthly_dates.append(prev_month)
            spy_ret = ((spy_values[i - 1] / prev_spy_value) - 1) * 100 if prev_spy_value else 0
            monthly_spy_returns.append(spy_ret)
            prev_value = portfolio_values[i - 1]
            prev_spy_value = spy_values[i - 1]
            prev_month = curr_month

    # Current drawdown
    peak = portfolio_values[0]
    current_drawdown = 0
    for val in portfolio_values:
        if val > peak:
            peak = val
        dd = (val - peak) / peak * 100 if peak else 0
        current_drawdown = dd
    current_drawdown = round(current_drawdown, 2)

    # Rolling Sharpe (using available monthly returns, annualized)
    if len(monthly_returns) >= 2:
        avg_monthly = statistics.mean(monthly_returns)
        std_monthly = statistics.stdev(monthly_returns) if len(monthly_returns) > 1 else 1
        rolling_sharpe = (avg_monthly / std_monthly) * math.sqrt(12) if std_monthly > 0 else 0
    else:
        rolling_sharpe = None

    # Backtest expectations — WALK-FORWARD, point-in-time (survivorship- & split-corrected),
    # S&P 500 top-100, 2012-02..2026-09 (176 months). Replaces the old non-walk-forward
    # figures (27.4% ann / 1.20 Sharpe), which were survivorship-biased and overstated.
    EXPECTED_WIN_RATE = 0.6761  # 67.6%
    EXPECTED_MONTHLY_RETURN = 1.53  # 18.3% / 12
    EXPECTED_MONTHLY_STD = 5.81  # 20.1% / sqrt(12)
    EXPECTED_ANNUAL_VOL = 20.1
    EXPECTED_SHARPE = 0.94
    EXPECTED_MAX_DD = -37.1

    # Win rate + binomial test
    if monthly_returns:
        wins = sum(1 for r in monthly_returns if r > 0)
        win_rate = wins / len(monthly_returns) * 100
        win_count = wins
        total_months = len(monthly_returns)
        # Binomial test: P(observing <= wins | n, p=0.706)
        # Low p-value means significantly underperforming
        win_pvalue = stats.binom.cdf(wins, total_months, EXPECTED_WIN_RATE)
    else:
        win_rate = None
        win_count = 0
        total_months = 0
        win_pvalue = None

    # Returns z-score
    if monthly_returns:
        n_months = len(monthly_returns)
        expected_cum_return = EXPECTED_MONTHLY_RETURN * n_months
        expected_cum_std = EXPECTED_MONTHLY_STD * math.sqrt(n_months)
        actual_cum_return = sum(monthly_returns)
        z_score = (actual_cum_return - expected_cum_return) / expected_cum_std if expected_cum_std else 0
    else:
        z_score = 0
        n_months = 0

    # Realized volatility + chi-squared test
    if len(monthly_returns) >= 2:
        realized_monthly_std = statistics.stdev(monthly_returns)
        realized_annual_vol = realized_monthly_std * math.sqrt(12)
        # Chi-squared test on variance
        # H0: variance = expected variance
        expected_monthly_var = EXPECTED_MONTHLY_STD ** 2
        sample_var = realized_monthly_std ** 2
        chi2_stat = (n_months - 1) * sample_var / expected_monthly_var
        # Two-tailed p-value
        vol_pvalue = 2 * min(
            stats.chi2.cdf(chi2_stat, n_months - 1),
            1 - stats.chi2.cdf(chi2_stat, n_months - 1)
        )
    else:
        realized_annual_vol = None
        vol_pvalue = None

    # Paired t-test: portfolio vs SPY monthly returns
    # H0: mean(portfolio - SPY) = 0, H1: mean(portfolio - SPY) > 0
    if len(monthly_returns) >= 2 and len(monthly_spy_returns) >= 2:
        excess_returns = [p - s for p, s in zip(monthly_returns, monthly_spy_returns)]
        t_stat, two_tailed_p = stats.ttest_1samp(excess_returns, 0)
        # One-tailed p-value (we care if portfolio > SPY)
        alpha_pvalue = two_tailed_p / 2 if t_stat > 0 else 1 - two_tailed_p / 2
    else:
        alpha_pvalue = None

    return {
        "dates": all_dates,
        "portfolio_values": portfolio_values,
        "spy_values": spy_values,
        "returns": round(portfolio_return, 2),
        "spy_returns": round(spy_return, 2),
        "initial_value": round(initial_portfolio_value, 2),
        "final_value": round(current_nlv, 2),
        "capital_injections": total_injections,
        # Monitoring metrics
        "current_drawdown": current_drawdown,
        "rolling_sharpe": round(rolling_sharpe, 2) if rolling_sharpe is not None else None,
        "win_rate": round(win_rate, 1) if win_rate is not None else None,
        "win_count": win_count,
        "total_months": total_months,
        "win_pvalue": round(win_pvalue, 3) if win_pvalue is not None else None,
        "z_score": round(z_score, 2),
        "realized_vol": round(realized_annual_vol, 1) if realized_annual_vol is not None else None,
        "vol_pvalue": round(vol_pvalue, 3) if vol_pvalue is not None else None,
        "alpha_pvalue": round(alpha_pvalue, 3) if alpha_pvalue is not None else None,
        "monthly_returns": [round(r, 2) for r in monthly_returns],
        # Expected values for comparison
        "expected_sharpe": EXPECTED_SHARPE,
        "expected_vol": EXPECTED_ANNUAL_VOL,
        "expected_max_dd": EXPECTED_MAX_DD,
    }


def save_equity_curve(output_path: str = "data/equity_curve.json"):
    """Generate and save equity curve data to JSON."""
    print("Generating equity curve...")
    curve_data = generate_equity_curve()

    with open(output_path, "w") as f:
        json.dump(curve_data, f, indent=2)

    print(f"Saved equity curve to {output_path}")
    print(f"  Period: {curve_data['dates'][0]} to {curve_data['dates'][-1]}")
    print(f"  Initial value: ${curve_data['initial_value']:,.2f}")
    print(f"  Final value: ${curve_data['final_value']:,.2f}")
    print(f"  Portfolio return: {curve_data['returns']:+.2f}%")
    print(f"  SPY return: {curve_data['spy_returns']:+.2f}%")

    return curve_data


if __name__ == "__main__":
    save_equity_curve()
