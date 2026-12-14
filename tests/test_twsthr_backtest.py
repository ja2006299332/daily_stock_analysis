# -*- coding: utf-8 -*-
"""scripts/twsthr 抓取解析與回測的離線測試（不連網）。"""

import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT_DIR = Path(__file__).resolve().parent.parent / "scripts" / "twsthr"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import twsthr_backtest as bt  # noqa: E402
import twsthr_fetch as fetch  # noqa: E402

HEADER = ["資料日期", "集保總張數", "總股東 人數", "平均張數/人", ">400張大股東 持有張數",
          ">400張大股東 持有百分比", ">400張大股東 人數", "400~600張人數", "600~800張人數",
          "800~1000張人數", ">1000張人數", ">1000張大股東 持有百分比", "收盤價"]


def _page(rows):
    cells = "".join(f"<td>{h}</td>" for h in HEADER)
    body = "".join("<tr><td></td>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
    return (f"<html><table><tr><td>x</td></tr></table>"
            f"<table><tr><td></td>{cells}</tr>{body}"
            f"<tr><td></td><td colspan=13>* 顏色識別: 紅色-成長</td></tr></table></html>")


def test_parse_weekly_table_sorts_and_converts():
    html = _page([
        ["20261211", "25,932,365", "3,371,844", "7.69", "22,529,835", "86.88", "2,599",
         "582", "343", "209", "1465", "84.15", "2010.00"],
        ["20261204", "25,932,370", "3,343,339", "7.76", "22,547,845", "86.95", "2,619",
         "588", "344", "218", "1469", "84.18", "2260.00"],
    ])
    df = fetch.parse_weekly_table(html)
    assert list(df.columns) == fetch.COLUMNS
    assert df["date"].tolist() == [pd.Timestamp("2026-12-04"), pd.Timestamp("2026-12-11")]
    assert df["holders"].tolist() == [3343339, 3371844]
    assert df["close"].iloc[-1] == 2010.0


def test_parse_weekly_table_raises_when_missing():
    with pytest.raises(ValueError):
        fetch.parse_weekly_table("<html><table><tr><td>無資料</td></tr></table></html>")


def _panel(n_weeks=30, codes=("A", "B", "C", "D", "E", "F")):
    dates = pd.date_range("2025-01-03", periods=n_weeks, freq="7D")
    holders = pd.DataFrame(1000.0, index=dates, columns=list(codes))
    big = pd.DataFrame(50.0, index=dates, columns=list(codes))
    close = pd.DataFrame(100.0, index=dates, columns=list(codes))
    return {"holders": holders, "big1000_pct": big, "close": close}


def test_rank_picks_concentrating_stock_and_enters_next_week():
    p = _panel()
    # A：大戶比例持續上升、股東人數持續下降 → 分數最高
    p["big1000_pct"]["A"] = 50.0 + pd.Series(range(30), index=p["close"].index) * 0.1
    p["holders"]["A"] = 1000.0 - pd.Series(range(30), index=p["close"].index)
    # A 的股價在訊號當週（第 4 筆）大漲：若程式偷看答案用當週收盤進場會吃到這段
    p["close"].loc[p["close"].index[4]:, "A"] = 200.0
    df = bt.backtest_rank(p, hold=4, top_frac=0.1, lookback=4, cost=0.0)
    first = df.iloc[0]
    assert first["picks"] == "A"
    assert first["entry_date"] == p["close"].index[5]
    # 進場在漲完之後，報酬應為 0，不是 +100%
    assert first["strategy"] == pytest.approx(0.0)


def test_streak_rule_triggers_and_respects_max_hold():
    p = _panel(n_weeks=20)
    idx = p["close"].index
    p["big1000_pct"]["B"] = 50.0 + pd.Series(range(20), index=idx) * 0.1
    p["holders"]["B"] = 1000.0 - pd.Series(range(20), index=idx)
    p["close"]["B"] = 100.0 + pd.Series(range(20), index=idx)
    trades = bt.backtest_streak(p, streak=3, reverse=2, max_hold=8, cost=0.0)
    first = trades.iloc[0]
    assert first["code"] == "B"
    assert first["signal_date"] == idx[3]  # 需要 3 次變化
    assert first["entry_date"] == idx[4]
    assert first["weeks"] == 8
    assert first["return"] == pytest.approx(112 / 104 - 1)


def test_summarize_excess_small_sample():
    s = bt.summarize_excess(pd.Series([0.01]))
    assert s.n == 1 and pd.isna(s.t_stat)


def test_big_mode_ignores_holders():
    p = _panel()
    idx = p["close"].index
    # A 大戶比例上升，但股東人數暴增；big 模式仍應選 A，combined 模式不應只看大戶
    p["big1000_pct"]["A"] = 50.0 + pd.Series(range(30), index=idx) * 0.1
    p["holders"]["A"] = 1000.0 + pd.Series(range(30), index=idx) * 100
    p["holders"]["B"] = 1000.0 - pd.Series(range(30), index=idx) * 10
    assert bt.backtest_rank(p, mode="big", cost=0.0).iloc[0]["picks"] == "A"
    with pytest.raises(ValueError):
        bt.rank_scores(p, mode="unknown")
