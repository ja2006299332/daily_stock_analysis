# -*- coding: utf-8 -*-
"""用神秘金字塔股權分散週資料回測兩個籌碼規則。

資料：twsthr_fetch.py 產生的 <代號>.csv（每週一列）。

時間規則（避免偷看答案）：
    第 i 週的持股資料（資料日期 t_i）只在週末後才能使用，
    所以一律在「下一筆資料日」t_{i+1} 的收盤價進場，之後也以資料日收盤價出場。

規則 C（橫向排名，主要規則）：
    --score big：只用「近 4 週 >1000張大股東持有百分比 變化」排名（最簡版本）。
    --score combined（預設）：每 hold 週，在所有股票中計算
        分數 = 排名百分位(近 4 週 >1000張大股東持有百分比 變化)
             + 排名百分位(−近 4 週 總股東人數 變化率)
    買分數前 top_frac 的股票等權重，持有 hold 週。
    兩個變化的單位不同（百分點 vs 變化率），所以用排名百分位相加，避免任何一項因尺度大而主導。
    基準 = 同期間全部有資料股票的等權重報酬。

規則 A（單檔時序，對照用）：
    >1000張比例連續 3 週上升 且 總股東人數連續 3 週下降 → 下一資料日收盤進場；
    任一條件連續 2 週反轉 → 下一資料日收盤出場；最多持有 max_hold 週。

成本：預設來回 0.585%（手續費 0.1425%×2 + 證交稅 0.3%，未計折讓；需查證你的券商費率）。

已知限制（報告中也會列出）：
    - 收盤價未還原除權息，配息會被算成虧損（策略與基準同樣受影響）。
    - 清單用今天的大型股，有存活者偏差。
    - 規則 A 的交易視窗會重疊，t 值會高估顯著性。

用法：
    python scripts/twsthr/twsthr_backtest.py --data .tmp/twsthr/raw
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

FIELDS = ["holders", "big1000_pct", "close"]
DEFAULT_COST = 0.001425 * 2 + 0.003


# ---------------------------------------------------------------- 資料

def load_panel(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """讀取所有 CSV，回傳 {欄位: 寬表(index=資料日, columns=代號)}。"""
    frames = {}
    for csv in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv, parse_dates=["date"])
        frames[csv.stem] = df.drop_duplicates("date").set_index("date")
    if not frames:
        raise FileNotFoundError(f"{data_dir} 沒有任何 CSV，請先執行 twsthr_fetch.py")
    return {f: pd.DataFrame({c: d[f] for c, d in frames.items()}).sort_index()
            for f in FIELDS}


def _pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


# ---------------------------------------------------------------- 規則 C

SCORE_MODES = ("combined", "big")


def rank_scores(panel: Dict[str, pd.DataFrame], lookback: int = 4,
                mode: str = "combined") -> pd.DataFrame:
    """mode="combined"：大戶比例變化 + 股東人數變化（各取排名百分位相加）；
    mode="big"：只用近 lookback 週 >1000張大股東持有百分比的變化（單一條件、無加權）。"""
    if mode not in SCORE_MODES:
        raise ValueError(f"未知的 score mode: {mode}")
    d_big = panel["big1000_pct"].diff(lookback)
    if mode == "big":
        return d_big
    d_holders = panel["holders"].pct_change(lookback, fill_method=None)
    valid = d_big.notna() & d_holders.notna()
    score = (d_big.where(valid).apply(_pct_rank, axis=1)
             + (-d_holders).where(valid).apply(_pct_rank, axis=1))
    return score


def backtest_rank(panel: Dict[str, pd.DataFrame], hold: int = 4, top_frac: float = 0.1,
                  lookback: int = 4, cost: float = DEFAULT_COST,
                  mode: str = "combined") -> pd.DataFrame:
    close = panel["close"]
    score = rank_scores(panel, lookback, mode)
    rows = []
    prev: set = set()
    n = len(close.index)
    for i in range(lookback, n - 1 - hold, hold):
        entry, exit_ = i + 1, i + 1 + hold
        ret = close.iloc[exit_] / close.iloc[entry] - 1
        s = score.iloc[i].dropna()
        s = s[ret[s.index].notna()]          # 進出場價格都要有
        if len(s) < 5:
            continue
        k = max(1, int(round(len(s) * top_frac)))
        picks = set(s.nlargest(k).index)
        turnover = len(picks - prev) / k
        prev = picks
        strat = ret[list(picks)].mean() - turnover * cost
        bench = ret[s.index].mean()
        rows.append({
            "signal_date": close.index[i], "entry_date": close.index[entry],
            "exit_date": close.index[exit_], "n_universe": len(s), "picks": ",".join(sorted(picks)),
            "turnover": turnover, "strategy": strat, "benchmark": bench,
            "excess": strat - bench,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 規則 A

def backtest_streak(panel: Dict[str, pd.DataFrame], streak: int = 3, reverse: int = 2,
                    max_hold: int = 8, cost: float = DEFAULT_COST) -> pd.DataFrame:
    close = panel["close"]
    n = len(close.index)
    trades = []
    for code in close.columns:
        up = panel["big1000_pct"][code].diff()
        dn = panel["holders"][code].diff()
        enter_sig = ((up > 0).rolling(streak).sum() == streak) & \
                    ((dn < 0).rolling(streak).sum() == streak)
        exit_sig = ((up < 0).rolling(reverse).sum() == reverse) | \
                   ((dn > 0).rolling(reverse).sum() == reverse)
        i = 0
        while i < n - 1:
            if not enter_sig.iloc[i]:
                i += 1
                continue
            entry = i + 1
            exit_ = None
            for j in range(entry, min(entry + max_hold, n - 1) + 1):
                if j == entry + max_hold:
                    exit_ = j
                    break
                if exit_sig.iloc[j] and j + 1 <= n - 1:
                    exit_ = j + 1
                    break
            if exit_ is None or exit_ > n - 1:
                break  # 資料結束時尚未出場，不計入
            p0, p1 = close[code].iloc[entry], close[code].iloc[exit_]
            if pd.isna(p0) or pd.isna(p1):
                i = exit_
                continue
            b = (close.iloc[exit_] / close.iloc[entry] - 1).mean()
            r = p1 / p0 - 1 - cost
            trades.append({
                "code": code, "signal_date": close.index[i], "entry_date": close.index[entry],
                "exit_date": close.index[exit_], "weeks": exit_ - entry,
                "return": r, "benchmark": b, "excess": r - b,
            })
            i = exit_
    return pd.DataFrame(trades)


# ---------------------------------------------------------------- 統計

@dataclass
class Summary:
    n: int
    mean_excess: float
    t_stat: float
    hit_rate: float


def summarize_excess(excess: pd.Series) -> Summary:
    x = excess.dropna()
    n = len(x)
    if n < 2:
        return Summary(n, float("nan"), float("nan"), float("nan"))
    sd = x.std(ddof=1)
    t = x.mean() / sd * math.sqrt(n) if sd > 0 else float("nan")
    return Summary(n, x.mean(), t, (x > 0).mean())


def max_drawdown(returns: pd.Series) -> float:
    curve = (1 + returns).cumprod()
    return float((curve / curve.cummax() - 1).min())


def report(rank_df: pd.DataFrame, streak_df: pd.DataFrame, hold: int,
           mode: str = "combined") -> str:
    lines = ["=" * 60, "規則 C：橫向排名（score=%s，每 %d 週換股）" % (mode, hold), "=" * 60]
    if rank_df.empty:
        lines.append("沒有可用的期間（資料不足）")
    else:
        s = summarize_excess(rank_df["excess"])
        per_year = 52 / hold
        cum_s = (1 + rank_df["strategy"]).prod() - 1
        cum_b = (1 + rank_df["benchmark"]).prod() - 1
        years = len(rank_df) / per_year
        lines += [
            f"期間：{rank_df['entry_date'].min().date()} ~ {rank_df['exit_date'].max().date()}"
            f"（{len(rank_df)} 期，約 {years:.1f} 年）",
            f"每期平均股票數：{rank_df['n_universe'].mean():.0f}，平均換手：{rank_df['turnover'].mean():.0%}",
            f"策略累積報酬：{cum_s:+.1%}   年化：{(1 + cum_s) ** (1 / years) - 1:+.1%}",
            f"基準累積報酬：{cum_b:+.1%}   年化：{(1 + cum_b) ** (1 / years) - 1:+.1%}",
            f"每期平均超額：{s.mean_excess:+.2%}   t 值：{s.t_stat:.2f}   勝過基準的期數比例：{s.hit_rate:.0%}",
            f"策略最大回撤：{max_drawdown(rank_df['strategy']):.1%}   基準：{max_drawdown(rank_df['benchmark']):.1%}",
        ]
    lines += ["", "=" * 60, "規則 A：大戶連增 + 股東人數連減（單檔）", "=" * 60]
    if streak_df.empty:
        lines.append("沒有任何交易被觸發")
    else:
        s = summarize_excess(streak_df["excess"])
        lines += [
            f"交易次數：{s.n}（{streak_df['code'].nunique()} 檔），平均持有 {streak_df['weeks'].mean():.1f} 週",
            f"平均每筆報酬（已扣成本）：{streak_df['return'].mean():+.2%}   勝率：{(streak_df['return'] > 0).mean():.0%}",
            f"平均每筆超額（vs 同期等權重）：{s.mean_excess:+.2%}   t 值：{s.t_stat:.2f}（交易重疊，會高估）",
        ]
    lines += ["", "判讀：|t| < 2 時，結果和運氣無法區分。",
              "限制：收盤價未還原除權息；清單有存活者偏差；成本為估計值。"]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path(".tmp/twsthr/raw"))
    p.add_argument("--hold", type=int, default=4, help="規則 C 持有/換股週數")
    p.add_argument("--top-frac", type=float, default=0.1, help="規則 C 買前多少比例")
    p.add_argument("--lookback", type=int, default=4, help="規則 C 回看週數")
    p.add_argument("--score", choices=SCORE_MODES, default="combined",
                   help="規則 C 分數：combined=大戶比例+股東人數；big=只用大戶比例")
    p.add_argument("--cost", type=float, default=DEFAULT_COST, help="來回交易成本")
    p.add_argument("--out", type=Path, default=None, help="輸出明細 CSV 的資料夾")
    args = p.parse_args(argv)

    panel = load_panel(args.data)
    rank_df = backtest_rank(panel, args.hold, args.top_frac, args.lookback, args.cost,
                           args.score)
    streak_df = backtest_streak(panel, cost=args.cost)
    print(f"載入 {panel['close'].shape[1]} 檔，{panel['close'].shape[0]} 個資料日")
    print(report(rank_df, streak_df, args.hold, args.score))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        rank_df.to_csv(args.out / "rule_c_periods.csv", index=False)
        streak_df.to_csv(args.out / "rule_a_trades.csv", index=False)
        print(f"\n明細已寫入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
