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


def _stock(n=20):
    idx = pd.date_range("2025-01-03", periods=n, freq="7D")
    return pd.DataFrame({"total_lots": 1000.0, "holders": 500.0, "big1000_pct": 50.0,
                         "close": 100.0}, index=idx)


def test_split_with_lagged_price_gap_is_adjusted():
    df = _stock()
    idx = df.index
    df.loc[idx[6]:, "close"] = 25.0          # 股價先斷層（1 股拆 4 股）
    df.loc[idx[9]:, "total_lots"] = 4000.0   # 集保張數 3 週後才更新
    df.loc[idx[9]:, "big1000_pct"] = 60.0    # 大戶比例機械性跳升
    adj, flag, events = bt.clean_stock(df)
    assert len(events) == 1 and events[0]["price_date"] == idx[6]
    assert adj["close"].tolist() == [25.0] * 20
    assert flag[idx[6]:idx[9]].all() and not flag[idx[10]:].any()


def test_merger_masks_signal_without_price_adjust():
    df = _stock()
    idx = df.index
    df.loc[idx[5]:, "total_lots"] = 1900.0   # 合併：張數 ×1.9，股價沒有斷層
    df.loc[idx[5]:, "close"] = 92.0
    adj, flag, events = bt.clean_stock(df)
    assert events[0]["price_date"] is None
    assert adj["close"].iloc[0] == 100.0
    assert flag.sum() == 1


def test_rank_ignores_mechanical_jump_from_capital_event():
    p = _panel()
    idx = p["close"].index
    p["big1000_pct"].loc[idx[3]:, "A"] = 70.0  # A 因分割大戶比例跳升
    p["big1000_pct"]["B"] = 50.0 + pd.Series(range(30), index=idx) * 0.01
    p["event"] = pd.DataFrame(False, index=idx, columns=p["close"].columns)
    p["event"].loc[idx[3], "A"] = True
    first = bt.backtest_rank(p, mode="big", cost=0.0).iloc[0]
    assert first["picks"] == "B"


def test_strength_keeps_winner_and_cuts_loser():
    p = _panel(n_weeks=30)
    idx = p["close"].index
    up = pd.Series([100 * 1.03 ** k for k in range(30)], index=idx)
    p["close"]["A"] = up                       # 持續走強：應一路續抱
    p["close"]["B"] = up.where(idx < idx[14], up.iloc[13] * 0.7)  # 第 14 週崩跌
    for c in "CDEF":
        p["close"][c] = 100.0 + pd.Series(range(30), index=idx) * 0.01 * (ord(c) - 66)
    wdf, tdf = bt.backtest_strength(p, slots=2, lookback=4, buy_frac=0.34, keep_frac=0.5,
                                    ma=4, stop=0.2, buy_cost=0.0, sell_cost=0.0)
    first_week = wdf.iloc[0]
    assert set(first_week["held"].split(",")) == {"A", "B"}
    # B 崩跌後，在下一個資料日（第 15 週）收盤賣出，不會用崩跌當週價格
    b_trade = tdf[tdf["code"] == "B"].iloc[0]
    assert b_trade["exit_date"] == idx[15]
    assert "A" not in set(tdf["code"])          # A 從未被汰除
    assert "A" in wdf.iloc[-1]["held"].split(",")


def test_strength_ma_disabled_still_trades():
    p = _panel(n_weeks=20)
    idx = p["close"].index
    p["close"]["A"] = pd.Series([100 * 1.02 ** k for k in range(20)], index=idx)
    wdf, _ = bt.backtest_strength(p, slots=1, ma=0, stop=1.0, buy_cost=0.0, sell_cost=0.0)
    assert (wdf["n_held"] > 0).any()


def test_parse_monthly_table():
    head = "".join(f"<td>{h}</td>" for h in ["資料月份", "開盤價", "收盤價", "最高價", "最低價", "漲跌", "平均價"])
    rows = "".join(f"<tr><td></td>{''.join(f'<td>{v}</td>' for v in r)}</tr>" for r in [
        ["2026-12", "2,270.00", "2,010.00", "2,350.00", "2,000.00", "-260.00", "2,186.11"],
        ["2026-11", "2,310.00", "2,180.00", "2,395.00", "1,970.00", "-190.00", "2,213.00"]])
    df = fetch.parse_monthly_table(f"<table><tr><td></td>{head}</tr>{rows}</table>")
    assert df["month"].tolist() == [pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-01")]
    assert df["open"].tolist() == [2310.0, 2270.0]


def test_strength_exec_price_uses_next_open():
    p = _panel(n_weeks=20)
    idx = p["close"].index
    p["close"]["A"] = pd.Series([100 * 1.05 ** k for k in range(20)], index=idx)
    opens = p["close"] * 0 + 50.0
    opens["A"] = p["close"]["A"].shift(1) * 1.01   # 開盤比前一期收盤高 1%
    wdf, tdf = bt.backtest_strength(p, slots=1, lookback=2, ma=0, stop=1.0,
                                    buy_cost=0.0, sell_cost=0.0, exec_price=opens)
    first = wdf[wdf["n_held"] > 0].iloc[0]
    # 持有報酬以開盤價計：open[t+1]/open[t]-1 = 5%
    assert first["strategy"] == pytest.approx(0.05)


def test_parse_site_universe():
    row = ("<tr><td>742</td><td align='left'><a href='./StockHolders.aspx?STOCK={c}' "
           "target='_Info'>{c}{n}</a></td><td align='right'>"
           "<a href='./StockHoldersTopWeek.aspx?CID={cid}' >{cat}</a></td></tr>")
    html = "<table>" + row.format(c="2330", n="台積電", cid="24", cat="半導體") \
        + row.format(c="1101", n="台泥", cid="1", cat="水泥") \
        + row.format(c="2330", n="台積電", cid="24", cat="半導體") + "</table>"
    uni = fetch.parse_site_universe(html)
    assert uni["code"].tolist() == ["1101", "2330"]
    assert uni.set_index("code").loc["2330", "category"] == "半導體"


def test_rank_decision_keeps_strong_and_cuts_weak():
    score = pd.Series({c: v for c, v in zip("ABCDEFGHIJ", range(10, 0, -1))})  # A 最強
    # 持有 C（第 3 強，前 30% 內）與 J（最弱）
    target, buys, sells = bt.rank_decision(score, {"C", "J"}, buy_frac=0.2, keep_frac=0.3)
    assert "C" in target and "J" in sells
    assert buys == {"A"} or buys == {"A", "B"}
    assert len(target) == 2


def test_adjust_monthly_restores_split():
    idx = pd.date_range("2020-01-01", periods=4, freq="MS")
    close = pd.DataFrame({"X": [100.0, 110.0, 27.5, 30.0]}, index=idx)
    # 第 3 個月 1 股拆 4 股：參考價 = 110/4 = 27.5，漲跌 = 0
    change = pd.DataFrame({"X": [0.0, 10.0, 0.0, 2.5]}, index=idx)
    ac, ao = bt.adjust_monthly({"close": close, "open": close.copy(), "change": change})
    assert ac["X"].tolist() == pytest.approx([25.0, 27.5, 27.5, 30.0])


def test_monthly_rank_trades_at_next_open():
    idx = pd.date_range("2020-01-01", periods=20, freq="MS")
    codes = [f"S{i}" for i in range(25)]
    opens = pd.DataFrame(100.0, index=idx, columns=codes)
    opens["S0"] = [100.0 * 1.1 ** k for k in range(20)]     # 一路走強
    score = opens.pct_change(3)
    tradable = pd.DataFrame(True, index=idx, columns=codes)
    w = bt.backtest_monthly_rank(score, opens, tradable, buy_frac=0.04, keep_frac=0.04,
                                 start=3, buy_cost=0.0, sell_cost=0.0)
    first = w.iloc[0]
    assert first["picks"] == "S0"
    assert first["strategy"] == pytest.approx(0.1)      # 下月開盤 → 再下月開盤
    assert first["benchmark"] == pytest.approx(0.1 / 25)
