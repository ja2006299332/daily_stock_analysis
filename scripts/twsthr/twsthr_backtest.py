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

股本事件（預設開啟，--no-adjust 關閉）：
    用集保總張數的跳動偵測分割/配股/合併；分割會還原股價斷層，事件前後的籌碼訊號一律遮蔽。

已知限制（報告中也會列出）：
    - 收盤價未還原現金股利，配息會被算成虧損（策略與基準同樣受影響）。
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

import numpy as np
import pandas as pd

FIELDS = ["holders", "big1000_pct", "close"]
DEFAULT_COST = 0.001425 * 2 + 0.003


# ---------------------------------------------------------------- 資料

def detect_capital_events(df: pd.DataFrame, event_thr: float = 0.05,
                          split_thr: float = 0.2, window: int = 8,
                          tol: float = 0.25) -> List[dict]:
    """只用網站欄位偵測股本變動（分割、配股、合併、減資）。

    - 集保總張數單週變動 > event_thr：視為股本事件，前後的籌碼數字不可直接比較。
    - 變動 > split_thr：在事件前後 window 週內找一週收盤價變化 ≈ 1/張數倍數
      （對數誤差 < tol × |log 倍數|），找到就視為分割，用該倍數還原之前的股價。
      找不到（例如合併、現增）則不調整股價，只遮蔽籌碼訊號。
    """
    df = df.sort_index()
    lots_ratio = df["total_lots"] / df["total_lots"].shift(1)
    log_px = (df["close"] / df["close"].shift(1)).apply(math.log)
    events = []
    for pos in range(1, len(df)):
        f = lots_ratio.iloc[pos]
        if pd.isna(f) or abs(f - 1) <= event_thr:
            continue
        ev = {"lots_date": df.index[pos], "factor": float(f), "price_date": None}
        if abs(f - 1) > split_thr:
            target = -math.log(f)
            lo, hi = max(1, pos - window), min(len(df) - 1, pos + window)
            cand = (log_px.iloc[lo:hi + 1] - target).abs().dropna()
            if not cand.empty and cand.min() < tol * abs(target):
                ev["price_date"] = cand.idxmin()
        events.append(ev)
    return events


def clean_stock(df: pd.DataFrame, **kwargs) -> tuple:
    """回傳 (還原股價後的 df, 事件週旗標 Series, 事件清單)。"""
    df = df.sort_index().copy()
    events = detect_capital_events(df, **kwargs)
    flag = pd.Series(False, index=df.index)
    for ev in events:
        dates = [ev["lots_date"]] + ([ev["price_date"]] if ev["price_date"] is not None else [])
        flag[(df.index >= min(dates)) & (df.index <= max(dates))] = True
        if ev["price_date"] is not None:
            df.loc[df.index < ev["price_date"], "close"] /= ev["factor"]
    return df, flag, events


def load_monthly_panel(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """讀取 twsthr_fetch.py --monthly-out 的月股價 CSV，回傳 {"open","close","high","low","change"}。"""
    frames = {}
    for csv in sorted(data_dir.glob("*.csv")):
        frames[csv.stem] = (pd.read_csv(csv, parse_dates=["month"])
                            .drop_duplicates("month").set_index("month"))
    if not frames:
        raise FileNotFoundError(f"{data_dir} 沒有任何月股價 CSV")
    return {f: pd.DataFrame({c: d[f] for c, d in frames.items()}).sort_index()
            for f in ("open", "close", "high", "low", "change")}


def load_panel(data_dir: Path, adjust: bool = True,
               events_out: Optional[List[dict]] = None) -> Dict[str, pd.DataFrame]:
    """讀取所有 CSV，回傳 {欄位: 寬表(index=資料日, columns=代號)}，另含 "event" 旗標表。

    adjust=True 時還原分割造成的股價斷層，並標記股本事件週（籌碼訊號會避開）。
    """
    frames, flags = {}, {}
    for csv in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv, parse_dates=["date"]).drop_duplicates("date").set_index("date")
        if adjust:
            df, flag, events = clean_stock(df)
            if events_out is not None:
                events_out.extend(dict(ev, code=csv.stem) for ev in events)
        else:
            flag = pd.Series(False, index=df.index)
        frames[csv.stem], flags[csv.stem] = df, flag
    if not frames:
        raise FileNotFoundError(f"{data_dir} 沒有任何 CSV，請先執行 twsthr_fetch.py")
    panel = {f: pd.DataFrame({c: d[f] for c, d in frames.items()}).sort_index()
             for f in FIELDS}
    panel["event"] = (pd.DataFrame(flags).reindex(panel["close"].index)
                      .astype("boolean").fillna(False).astype(bool))
    return panel


def event_mask(panel: Dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    """回看 window 週內有股本事件 → True（該週籌碼變化不可信）。"""
    ev = panel.get("event")
    if ev is None:
        return pd.DataFrame(False, index=panel["close"].index, columns=panel["close"].columns)
    return ev.astype(float).rolling(window, min_periods=1).max().fillna(0).astype(bool)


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
    d_big = panel["big1000_pct"].diff(lookback).where(~event_mask(panel, lookback))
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
                    ((dn < 0).rolling(streak).sum() == streak) & \
                    ~event_mask(panel, streak)[code]
        exit_sig = (((up < 0).rolling(reverse).sum() == reverse) |
                    ((dn > 0).rolling(reverse).sum() == reverse)) & \
            ~event_mask(panel, reverse)[code]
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


# ---------------------------------------------------------------- 規則 M（汰弱留強）

BUY_COST = 0.001425
SELL_COST = 0.001425 + 0.003


def backtest_strength(panel: Dict[str, pd.DataFrame], slots: int = 5, lookback: int = 4,
                      buy_frac: float = 0.1, keep_frac: float = 0.4, ma: int = 8,
                      stop: float = 0.2, chip_confirm: bool = False,
                      buy_cost: float = BUY_COST, sell_cost: float = SELL_COST,
                      exec_price: Optional[pd.DataFrame] = None) -> tuple:
    """以股價強弱做汰弱留強，每週檢查一次。

    強弱 = 近 lookback 週漲幅的橫向排名百分位（1 = 最強）。
    - 選強進場：排名在前 buy_frac，且收盤價在 ma 週均線之上；
      chip_confirm=True 時另需近 lookback 週 >1000張比例上升（籌碼確認，股本事件週不算）。
    - 留強：已持有者只要排名仍在前 keep_frac、在均線之上、且未從持有後高點回落 stop，就續抱。
    - 汰弱：任一條件不成立即賣出，空出的位置補進目前最強的候選股。
    - 部位：最多 slots 檔，每檔 1/slots 資金，沒補滿的部位放現金（報酬 0）。
    時間：第 i 個資料日收盤後決策，第 i+1 個資料日成交。
    exec_price=None 時以第 i+1 期收盤價成交（週資料）；給定時（例如月資料的開盤價表）
    以 exec_price 第 i+1 期價格成交，持有報酬也以 exec_price 計算。

    回傳 (每週績效 DataFrame, 交易明細 DataFrame)。
    """
    close = panel["close"]
    dates, codes = close.index, list(close.columns)
    c = close.to_numpy(dtype=float)
    ex_df = close if exec_price is None else exec_price.reindex_like(close)
    e = ex_df.to_numpy(dtype=float)
    px = ex_df.ffill().to_numpy(dtype=float)
    mom = close / close.shift(lookback) - 1
    rank = mom.rank(axis=1, pct=True).to_numpy(dtype=float)
    if ma > 1:
        ma_line = close.rolling(ma, min_periods=ma).mean().to_numpy(dtype=float)
    else:  # ma<=1：不套用均線過濾
        ma_line = np.full(c.shape, -np.inf)
    if chip_confirm:
        chip_ok = ((panel["big1000_pct"].diff(lookback) > 0)
                   & ~event_mask(panel, lookback)).to_numpy(dtype=bool)
    col_idx = np.arange(len(codes))
    n = len(dates)
    held: Dict[int, dict] = {}   # 欄位位置 → 部位（插入順序 = 進場順序）
    weeks, trades = [], []
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(max(lookback, ma), n - 2):
            c_i, r_i, m_i = c[i], rank[i], ma_line[i]
            exe = i + 1
            c_exe = e[exe]
            sells, buys = [], []
            for j, pos in held.items():
                if np.isnan(c_i[j]):
                    continue
                pos["peak"] = max(pos["peak"], c_i[j])
                weak = (not r_i[j] >= 1 - keep_frac) or c_i[j] < m_i[j] \
                    or c_i[j] <= pos["peak"] * (1 - stop)
                if weak and not np.isnan(c_exe[j]):
                    sells.append(j)
            for j in sells:
                pos = held.pop(j)
                trades.append({"code": codes[j], "entry_date": dates[pos["entry"]],
                               "exit_date": dates[exe], "weeks": exe - pos["entry"],
                               "return": c_exe[j] / pos["price"] - 1 - buy_cost - sell_cost})
            ok = (r_i >= 1 - buy_frac) & (c_i > m_i) & ~np.isnan(c_exe)
            if chip_confirm:
                ok &= chip_ok[i]
            cand = col_idx[ok]
            cand = cand[np.lexsort((cand, -r_i[cand]))]   # 強到弱；同分依欄位順序
            sold = set(sells)
            for j in cand:
                if len(held) >= slots:
                    break
                if j in held or j in sold:
                    continue
                held[j] = {"entry": exe, "price": c_exe[j], "peak": c_exe[j]}
                buys.append(j)
            wk = px[exe + 1] / px[exe] - 1
            gross = sum(wk[j] for j in held if not np.isnan(wk[j])) / slots
            cost = (len(buys) * buy_cost + len(sells) * sell_cost) / slots
            valid = ~np.isnan(e[exe + 1]) & ~np.isnan(c_exe)
            weeks.append({"date": dates[exe + 1], "strategy": gross - cost,
                          "benchmark": float(np.mean(wk[valid])) if valid.any() else float("nan"),
                          "n_held": len(held), "buys": len(buys), "sells": len(sells),
                          "held": ",".join(sorted(codes[j] for j in held))})
    wdf = pd.DataFrame(weeks)
    if not wdf.empty:
        wdf["excess"] = wdf["strategy"] - wdf["benchmark"]
    return wdf, pd.DataFrame(trades)


def summarize_weekly(wdf: pd.DataFrame, periods_per_year: int = 52) -> dict:
    """excess_4w：每 4 期的平均超額（週資料 ≈ 每月；月資料時為每 4 個月）。"""
    years = len(wdf) / periods_per_year
    cum_s = (1 + wdf["strategy"]).prod() - 1
    cum_b = (1 + wdf["benchmark"]).prod() - 1
    s = summarize_excess(wdf["excess"])
    return {"weeks": len(wdf), "cum": cum_s, "cum_bench": cum_b,
            "ann": (1 + cum_s) ** (1 / years) - 1, "ann_bench": (1 + cum_b) ** (1 / years) - 1,
            "excess_4w": s.mean_excess * 4, "t": s.t_stat, "mdd": max_drawdown(wdf["strategy"]),
            "mdd_bench": max_drawdown(wdf["benchmark"]),
            "avg_held": wdf["n_held"].mean(), "trades_per_year": wdf["buys"].sum() / years}


# ---------------------------------------------------------------- 月頻動能（全站）

def adjust_monthly(monthly: Dict[str, pd.DataFrame], thr: float = 0.005) -> tuple:
    """用月表「漲跌」欄還原分割/除權息，回傳 (還原收盤, 還原開盤)。

    漲跌 = 收盤 − 參考價；參考價 ≠ 前月收盤時，倍數 = 前月收盤 / 參考價，
    把該月以前的價格除以倍數（總報酬口徑）。倍數不在 0.1~10 之間視為資料異常，不調整。
    還原正確性需查證（例：6669 月表倍數 3.72，週表張數倍數 2.76）。
    """
    c, o, chg = monthly["close"], monthly["open"], monthly["change"]
    factor = c.shift(1) / (c - chg)
    factor = factor.where(((factor - 1).abs() > thr) & (factor > 0.1) & (factor < 10))
    ac, ao = c.copy(), o.copy()
    for code in c.columns:
        for d, v in factor[code].dropna().items():
            ac.loc[ac.index < d, code] /= v
            ao.loc[ao.index < d, code] /= v
    return ac, ao


def size_proxy(monthly_close: pd.DataFrame, weekly_dir: Path) -> pd.DataFrame:
    """市值代理 = 最早一筆集保總張數 × 當月（未還原）收盤。網站沒有更早的張數，屬近似。"""
    lots = {}
    for csv in weekly_dir.glob("*.csv"):
        d = pd.read_csv(csv, usecols=["date", "total_lots"]).sort_values("date")
        if not d.empty:
            lots[csv.stem] = d["total_lots"].iloc[0]
    return monthly_close.mul(pd.Series(lots).reindex(monthly_close.columns), axis=1)


def tradable_mask(size: pd.DataFrame, drop_frac: float = 0.2) -> pd.DataFrame:
    """每期排除市值代理最小的 drop_frac（流動性差、成本高）。"""
    return size.ge(size.quantile(drop_frac, axis=1), axis=0) & size.notna()


def momentum_12_1(adj_close: pd.DataFrame) -> pd.DataFrame:
    """12-1 月動能：跳過最近 1 個月，看之前 11 個月的漲幅。"""
    return adj_close.shift(1) / adj_close.shift(12) - 1


def rank_decision(score: pd.Series, held: set, buy_frac: float = 0.1,
                  keep_frac: float = 0.3) -> tuple:
    """汰弱留強決策：持股仍在前 keep_frac 就留；前 buy_frac 的強者補進，目標檔數 = 前 buy_frac 的檔數。

    回傳 (target, buys, sells)。score 只含可交易、有效的股票。
    """
    s = score.dropna()
    if s.empty:
        return set(), set(), set(held)
    pct = s.rank(pct=True)
    keep = {x for x in held if x in pct.index and pct[x] >= 1 - keep_frac}
    k = max(1, int(round(len(s) * buy_frac)))
    target = set(keep)
    for x in pct[pct >= 1 - buy_frac].sort_values(ascending=False).index:
        if len(target) >= max(k, len(keep)):
            break
        target.add(x)
    return target, target - set(held), set(held) - target


def backtest_monthly_rank(score: pd.DataFrame, adj_open: pd.DataFrame,
                          tradable: pd.DataFrame, buy_frac: float = 0.1,
                          keep_frac: float = 0.3, start: int = 13, min_names: int = 20,
                          buy_cost: float = BUY_COST, sell_cost: float = SELL_COST) -> pd.DataFrame:
    """月底以 score 決策、下月開盤成交、持有到再下月開盤。基準 = 同期可交易股等權重。"""
    ret = adj_open.shift(-1) / adj_open - 1
    held: set = set()
    rows = []
    for i in range(start, len(score.index) - 2):
        s = score.iloc[i].where(tradable.iloc[i]).dropna()
        s = s[ret.iloc[i + 1][s.index].notna()]
        if len(s) < min_names:
            continue
        target, buys, sells = rank_decision(s, held, buy_frac, keep_frac)
        rr = ret.iloc[i + 1]
        n = max(len(target), 1)
        rows.append({"date": score.index[i + 1], "n": len(target), "turn": len(buys) / n,
                     "strategy": rr[list(target)].mean() - (len(buys) * buy_cost + len(sells) * sell_cost) / n,
                     "benchmark": rr[s.index].mean(), "picks": ",".join(sorted(target))})
        held = target
    out = pd.DataFrame(rows)
    if not out.empty:
        out["excess"] = out["strategy"] - out["benchmark"]
    return out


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
              "限制：未還原現金股利；清單有存活者偏差；成本為估計值。"]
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
    p.add_argument("--no-adjust", action="store_true",
                   help="不偵測股本事件、不還原分割股價（對照用）")
    args = p.parse_args(argv)

    events: List[dict] = []
    panel = load_panel(args.data, adjust=not args.no_adjust, events_out=events)
    rank_df = backtest_rank(panel, args.hold, args.top_frac, args.lookback, args.cost,
                           args.score)
    streak_df = backtest_streak(panel, cost=args.cost)
    strength = {name: backtest_strength(panel, chip_confirm=chip)
                for name, chip in (("M1 汰弱留強", False), ("M2 汰弱留強+籌碼確認", True))}
    print(f"載入 {panel['close'].shape[1]} 檔，{panel['close'].shape[0]} 個資料日")
    if not args.no_adjust:
        n_split = sum(ev["price_date"] is not None for ev in events)
        print(f"股本事件 {len(events)} 筆（其中還原分割股價 {n_split} 筆），事件後籌碼訊號已遮蔽")
        for ev in events:
            if ev["price_date"] is not None:
                print(f"  分割還原 {ev['code']}：張數 ×{ev['factor']:.3f}（{ev['lots_date'].date()}），"
                      f"股價斷層 {ev['price_date'].date()}")
    print(report(rank_df, streak_df, args.hold, args.score))
    print("\n" + "=" * 60 + "\n規則 M：股價強弱汰弱留強（每週檢查，最多 5 檔）\n" + "=" * 60)
    for name, (wdf, tdf) in strength.items():
        if wdf.empty:
            print(f"{name}：資料不足")
            continue
        m = summarize_weekly(wdf)
        win = (tdf["return"] > 0).mean() if not tdf.empty else float("nan")
        print(f"{name}：累積 {m['cum']:+.1%}（年化 {m['ann']:+.1%}），基準 {m['cum_bench']:+.1%}"
              f"（年化 {m['ann_bench']:+.1%}）\n  每 4 週超額 {m['excess_4w']:+.2%}，t={m['t']:.2f}，"
              f"最大回撤 {m['mdd']:.1%}（基準 {m['mdd_bench']:.1%}），平均持股 {m['avg_held']:.1f} 檔，"
              f"每年 {m['trades_per_year']:.0f} 筆交易，勝率 {win:.0%}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        rank_df.to_csv(args.out / "rule_c_periods.csv", index=False)
        streak_df.to_csv(args.out / "rule_a_trades.csv", index=False)
        print(f"\n明細已寫入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
