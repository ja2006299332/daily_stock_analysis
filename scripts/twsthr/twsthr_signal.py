# -*- coding: utf-8 -*-
"""產生「本月汰弱留強」下單清單（只用神秘金字塔個股頁資料）。

規則與 twsthr_backtest.backtest_monthly_rank 完全相同（共用 rank_decision）：
    分數 = 12-1 月動能（還原後收盤）
    可交易 = 排除市值代理最小 20%
    買進 = 排名前 buy_frac；續抱 = 仍在前 keep_frac；其餘賣出
    以最近一個「完整月份」月底資料決策，下個月第一個交易日開盤執行。

用法：
    python scripts/twsthr/twsthr_signal.py \
        --monthly .tmp/twsthr/all/monthly --weekly .tmp/twsthr/all/weekly \
        --holdings my_holdings.txt
（holdings 檔：一行一個代號；沒有就當作空手）

這只是研究工具，不構成投資建議；回測有效不代表未來有效。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twsthr_backtest as bt  # noqa: E402
from twsthr_fetch import read_universe  # noqa: E402


def build_signal(monthly_dir: Path, weekly_dir: Path, held: set, asof: Optional[str] = None,
                 buy_frac: float = 0.1, keep_frac: float = 0.3, drop_frac: float = 0.2) -> dict:
    monthly = bt.load_monthly_panel(monthly_dir)
    adj_close, _ = bt.adjust_monthly(monthly)
    tradable = bt.tradable_mask(bt.size_proxy(monthly["close"], weekly_dir), drop_frac)
    score = bt.momentum_12_1(adj_close)
    if asof:
        month = pd.Timestamp(asof).to_period("M").to_timestamp()
    else:  # 預設用上一個月：本月尚未結束，月底資料不完整
        month = (pd.Timestamp.today().to_period("M") - 1).to_timestamp()
    if month not in score.index:
        raise ValueError(f"資料中沒有 {month:%Y-%m}（可用 {score.index.min():%Y-%m} ~ {score.index.max():%Y-%m}）")
    row = score.loc[month].where(tradable.loc[month]).dropna()
    target, buys, sells = bt.rank_decision(row, held, buy_frac, keep_frac)
    pct = row.rank(pct=True)
    return {"month": month, "n_universe": len(row), "target": target, "buys": buys,
            "sells": sells, "keeps": target & held, "score": row, "pct": pct}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--monthly", type=Path, default=Path(".tmp/twsthr/all/monthly"))
    p.add_argument("--weekly", type=Path, default=Path(".tmp/twsthr/all/weekly"))
    p.add_argument("--holdings", type=Path, default=None, help="目前持股代號檔（一行一檔）")
    p.add_argument("--asof", default=None, help="決策月份 YYYY-MM（預設上個月）")
    p.add_argument("--buy-frac", type=float, default=0.1)
    p.add_argument("--keep-frac", type=float, default=0.3)
    args = p.parse_args(argv)

    held = set(read_universe(args.holdings)) if args.holdings else set()
    sig = build_signal(args.monthly, args.weekly, held, args.asof, args.buy_frac, args.keep_frac)

    def fmt(codes):
        return ", ".join(f"{c}({sig['pct'].get(c, float('nan')):.0%})" for c in
                         sorted(codes, key=lambda c: -sig["pct"].get(c, 0))) or "（無）"

    print(f"決策月份 {sig['month']:%Y-%m}，可交易 {sig['n_universe']} 檔；"
          f"目標持股 {len(sig['target'])} 檔（括號內為動能排名百分位）")
    print(f"買進 {len(sig['buys'])}：{fmt(sig['buys'])}")
    print(f"續抱 {len(sig['keeps'])}：{fmt(sig['keeps'])}")
    print(f"賣出 {len(sig['sells'])}：{fmt(sig['sells'])}")
    print("執行：下個月第一個交易日開盤，等權重。僅供研究，不構成投資建議。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
