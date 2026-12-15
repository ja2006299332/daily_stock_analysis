"""PIKA — 會成長的台指期多訊號學習機器人（動能 + 流動性 + 波動度）

用途
  讀入 1 分 K（XQ `export_1min.xs` 匯出格式：date,time,open,high,low,close,volume），
  每天在兩個決策點預測下一段行情方向，並用「滾動前進（walk-forward）」方式每月重新學習：
    - 夜盤：13:44 決定，持有到 04:59（含 13:45→15:00 空檔）
    - 日盤：開盤第一根收盤決定，持有到 13:44
  「會成長」= 每個月把新資料加入重新訓練，越新的資料權重越大（半衰期可調），
  所以模型會跟著市場變化調整各訊號的權重。

不偷看未來
  - 所有特徵只用決策當下已知的資料
  - 第 m 個月的預測，只用第 m 個月以前的資料訓練
  - 標準化參數也只用訓練資料計算

模型
  L2 正則化邏輯回歸（純 numpy，不需額外套件），輸出「上漲機率」p。
  |p - 0.5| 越大代表訊號越強 → 口數越多（汰弱留強：強訊號加碼，弱訊號不做）。

用法
  python scripts/xq/pika.py --csv TX_1min.csv
  python scripts/xq/pika.py --csv TX_1min.csv --start 2021-01 --half-life 500 --edge 0.03 --slip 1
輸出
  逐年績效、各訊號權重隨時間的變化、最新模型係數（--save-model 指定 JSON 路徑）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

POINT_VALUE = 200          # 大台每點 200 元
FEE_PER_SIDE = 128         # 每口每邊手續費＋稅（同截圖設定）


# ---------------------------------------------------------------- 資料
def load_1min(path: str) -> pd.DataFrame:
    """讀 XQ 匯出的 1 分 K，並標上「交易日」與時段（D 日盤 / N 夜盤）。"""
    d = pd.read_csv(path)
    d.columns = [c.strip().lower() for c in d.columns]
    dt = pd.to_datetime(d["date"].astype(str).str.replace("-", "").str.replace("/", "").str.zfill(8)
                        + d["time"].astype(str).str.replace(":", "").str.zfill(6), format="%Y%m%d%H%M%S")
    d["dt"] = dt
    hm = dt.dt.hour * 100 + dt.dt.minute
    d["sess"] = np.where((hm >= 845) & (hm <= 1344), "D", np.where((hm >= 1500) | (hm <= 459), "N", ""))
    d = d[d.sess != ""].sort_values("dt").reset_index(drop=True)
    # 夜盤歸屬：K 棒時間之後的第一個日盤交易日
    day_dates = np.array(sorted(d.loc[d.sess == "D", "dt"].dt.normalize().unique()))
    key = d["dt"].values
    nxt = np.searchsorted(day_dates, key, side="left")
    is_day = (d.sess == "D").values
    td = np.where(is_day, d["dt"].dt.normalize().values,
                  day_dates[np.minimum(nxt, len(day_dates) - 1)])
    d["tdate"] = pd.to_datetime(td)
    d.loc[(~is_day) & (nxt >= len(day_dates)), "tdate"] = pd.NaT
    return d.dropna(subset=["tdate"])


def session_bars(d: pd.DataFrame) -> pd.DataFrame:
    """每個交易日彙整成：前一晚夜盤 + 當天日盤 的開高低收量。"""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    D = d[d.sess == "D"].groupby("tdate").agg(agg).add_prefix("d_")
    N = d[d.sess == "N"].groupby("tdate").agg(agg).add_prefix("n_")
    # 日盤第一根收盤（日盤決策時點）
    first = d[d.sess == "D"].groupby("tdate").nth(1)[["tdate", "open"]].set_index("tdate")["open"].rename("d_entry")
    out = D.join(N, how="left").join(first, how="left")
    return out.dropna(subset=["d_open", "d_close"])


# ---------------------------------------------------------------- 特徵
def build_features(s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳 (夜盤特徵, 日盤特徵)。index = 決策所在交易日。"""
    c = s.d_close
    rng = pd.concat([s.d_high, s.n_high], axis=1).max(axis=1) - pd.concat([s.d_low, s.n_low], axis=1).min(axis=1)
    atr20 = rng.rolling(20).mean()
    atr5 = rng.rolling(5).mean()
    vol = s.d_volume + s.n_volume.fillna(0)
    ret1 = c.pct_change()
    f = pd.DataFrame(index=s.index)
    # 動能
    for k in (1, 5, 10, 20):
        f[f"mom_{k}"] = c / c.shift(k) - 1
    f["mom_day"] = s.d_close / s.d_open - 1                  # 今天日盤漲跌
    f["mom_night"] = s.n_close / s.n_open - 1                # 昨晚夜盤漲跌
    # 流動性
    f["liq_vol_ratio"] = vol / vol.rolling(20).mean() - 1    # 今天量 / 20 日均量
    f["liq_vol_trend"] = vol.rolling(5).mean() / vol.rolling(20).mean() - 1
    f["liq_amihud"] = (ret1.abs() / vol).rolling(20).mean() / (ret1.abs() / vol).rolling(250, min_periods=60).mean() - 1
    # 波動度
    f["vol_atr_pct"] = atr20 / c
    f["vol_regime"] = f["vol_atr_pct"] / f["vol_atr_pct"].rolling(250, min_periods=60).median() - 1
    f["vol_short_long"] = atr5 / atr20 - 1
    f["vol_today"] = rng / atr20 - 1
    # 日曆（前面研究證實有用）
    idx = pd.Series(s.index, index=s.index)
    f["cal_friday"] = (idx.dt.weekday == 4).astype(float)
    f["cal_month_end"] = (idx.dt.day >= idx.dt.days_in_month - 4).astype(float)

    night = f.copy()                                         # 13:44 決策：全部已知
    day = f.shift(1).copy()                                  # 日盤決策：用昨天收盤後的特徵
    day["gap"] = (s.d_open - s.n_close) / s.n_close          # 加上今天開盤跳空
    day["night_move"] = s.n_close / s.d_close.shift(1) - 1   # 昨天 13:45 → 今天 05:00
    day["cal_friday"] = (idx.dt.weekday == 0).astype(float)  # 週一（剛過週末）
    return night, day


def build_targets(s: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """夜盤報酬（點）：今天 13:44 收盤 → 下一個交易日的夜盤收盤；日盤報酬（點）：第二根開盤 → 收盤。"""
    night_pts = s.n_close.shift(-1) - s.d_close
    day_pts = s.d_close - s.d_entry
    return night_pts, day_pts


# ---------------------------------------------------------------- 模型
def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """加權 L2 邏輯回歸（Newton 法）。回傳含截距的係數。"""
    Xb = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(Xb.shape[1])
    reg = np.full(Xb.shape[1], l2)
    reg[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ beta, -30, 30)))
        g = Xb.T @ (w * (p - y)) + reg * beta
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + np.diag(reg)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-6:
            break
    return beta


def walk_forward(F: pd.DataFrame, pts: pd.Series, start: str, half_life: float, l2: float,
                 min_train: int = 250) -> tuple[pd.Series, pd.DataFrame]:
    """每月重新訓練（擴張視窗 + 時間衰減權重），預測當月每天的上漲機率。"""
    data = F.join(pts.rename("pts")).replace([np.inf, -np.inf], np.nan).dropna()
    cols = list(F.columns)
    months = pd.period_range(pd.Period(start, "M"), data.index.max().to_period("M"), freq="M")
    probs, coefs = [], []
    for m in months:
        train = data[data.index < m.start_time]
        test = data[(data.index >= m.start_time) & (data.index <= m.end_time)]
        if len(train) < min_train or test.empty:
            continue
        mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)
        Xtr = ((train[cols] - mu) / sd).clip(-5, 5).values
        age = np.arange(len(train))[::-1]                    # 0 = 最新
        w = 0.5 ** (age / half_life)
        w = w / w.mean()
        beta = fit_logistic(Xtr, (train.pts > 0).astype(float).values, w, l2)
        Xte = ((test[cols] - mu) / sd).clip(-5, 5).values
        p = 1 / (1 + np.exp(-(np.column_stack([np.ones(len(Xte)), Xte]) @ beta)))
        probs.append(pd.Series(p, index=test.index))
        coefs.append(pd.Series(beta, index=["const"] + cols, name=m.start_time))
    return pd.concat(probs), pd.DataFrame(coefs)


# ---------------------------------------------------------------- 交易與績效
def trade_pnl(prob: pd.Series, pts: pd.Series, edge: float, max_lots: int, slip: float, long_only: bool) -> pd.Series:
    """機率偏離 0.5 超過 edge 才交易；偏離越多口數越多（最多 max_lots）。"""
    strength = (prob - 0.5).abs()
    side = np.sign(prob - 0.5)
    if long_only:
        side = side.clip(lower=0)
    lots = np.where(strength > edge, np.minimum(max_lots, np.floor(strength / edge)), 0) * side
    lots = pd.Series(lots, index=prob.index)
    cost = 2 * (FEE_PER_SIDE + slip * POINT_VALUE)
    pnl = lots * pts.reindex(prob.index) * POINT_VALUE - lots.abs() * cost
    return pnl.fillna(0)


def summarize(pnl: pd.Series, label: str) -> None:
    print(f"\n== {label}")
    print(f"{'期間':10s}{'淨利':>12s}{'最大回撤':>12s}{'淨利/回撤':>10s}{'獲利因子':>9s}{'交易天數':>9s}{'勝率':>7s}")
    groups = [(str(y), pnl[str(y)]) for y in sorted(set(pnl.index.year))] + [("全期", pnl)]
    for name, t in groups:
        t = t[t != 0]
        if t.empty:
            continue
        eq = t.cumsum()
        mdd = (eq - eq.cummax()).min()
        pf = t[t > 0].sum() / -t[t < 0].sum() if (t < 0).any() else float("inf")
        ratio = t.sum() / abs(mdd) if mdd < 0 else float("inf")
        print(f"{name:10s}{t.sum():>12,.0f}{mdd:>12,.0f}{ratio:>10.2f}{pf:>9.2f}{len(t):>9d}{(t > 0).mean():>7.0%}")


def run_meta(Fn: pd.DataFrame, Fd: pd.DataFrame, yn: pd.Series, yd: pd.Series, a: argparse.Namespace) -> None:
    """統合標記（meta-labeling）：已驗證的規則決定方向，模型只學「這次訊號會不會賺」。
    規則：夜盤做多 = 10 日上漲、非週五、非月底；日盤做空 = 開盤跳空 <= -0.5%。"""
    cost = 2 * (FEE_PER_SIDE + a.slip * POINT_VALUE)
    base_n = (Fn.mom_10 > 0) & (Fn.cal_friday == 0) & (Fn.cal_month_end == 0)
    base_d = Fd.gap <= -0.005
    rules = [("夜盤做多", Fn[base_n], yn, 1), ("日盤跳空做空", Fd[base_d], yd, -1)]
    total_rule, total_ml = [], []
    for name, F, y, side in rules:
        pts = (y * side).reindex(F.index)                    # 以「規則方向」計的點數
        prob, coef = walk_forward(F, pts, a.start, a.half_life, a.l2, min_train=120)
        rule_pnl = (pts.reindex(prob.index) * POINT_VALUE - cost).fillna(0)
        ml_pnl = rule_pnl.where(prob > a.meta_threshold, 0.0)
        summarize(rule_pnl, f"{name}：只用規則（同期間）")
        summarize(ml_pnl, f"{name}：規則 + 模型把關（勝率預測 > {a.meta_threshold}）")
        last = coef.iloc[-1].drop("const").sort_values()
        print("  最近學到的權重（正=訊號更可能賺）：" + "  ".join(f"{k}:{v:+.2f}" for k, v in last.items()))
        total_rule.append(rule_pnl)
        total_ml.append(ml_pnl)
    summarize(pd.concat(total_rule, axis=1, sort=True).fillna(0).sum(axis=1), "合計：只用規則")
    summarize(pd.concat(total_ml, axis=1, sort=True).fillna(0).sum(axis=1), "合計：規則 + 模型把關")


def main() -> None:
    ap = argparse.ArgumentParser(description="PIKA：會成長的台指期多訊號學習機器人")
    ap.add_argument("--csv", required=True, help="1 分 K CSV（date,time,open,high,low,close,volume）")
    ap.add_argument("--start", default="2021-01", help="第一個預測月份（之前的資料只拿來訓練）")
    ap.add_argument("--half-life", type=float, default=500, help="資料權重半衰期（交易日）")
    ap.add_argument("--l2", type=float, default=5.0, help="正則化強度")
    ap.add_argument("--edge", type=float, default=0.03, help="機率偏離 0.5 多少才交易")
    ap.add_argument("--max-lots", type=int, default=3)
    ap.add_argument("--slip", type=float, default=0.0, help="每邊滑價點數")
    ap.add_argument("--save-model", default="", help="把最新係數存成 JSON")
    ap.add_argument("--mode", choices=["meta", "direct"], default="meta",
                    help="meta：規則決定方向、模型決定做不做（預設）；direct：模型直接預測漲跌")
    ap.add_argument("--meta-threshold", type=float, default=0.5, help="meta 模式：勝率預測高於此值才做")
    a = ap.parse_args()

    s = session_bars(load_1min(a.csv))
    Fn, Fd = build_features(s)
    yn, yd = build_targets(s)
    if a.mode == "meta":
        run_meta(Fn, Fd, yn, yd, a)
        return
    out = {}
    for name, F, y, long_only in [("夜盤", Fn, yn, False), ("日盤", Fd, yd, False)]:
        prob, coef = walk_forward(F, y, a.start, a.half_life, a.l2)
        pnl = trade_pnl(prob, y, a.edge, a.max_lots, a.slip, long_only)
        summarize(pnl, f"{name}（walk-forward，每月重新學習）")
        print("  最近一次學到的訊號權重（標準化後，正=偏多）：")
        last = coef.iloc[-1].drop("const").sort_values()
        print("   " + "  ".join(f"{k}:{v:+.2f}" for k, v in last.items()))
        first = coef.iloc[0].drop("const")
        moved = (coef.iloc[-1].drop("const") - first).abs().sort_values(ascending=False).head(3)
        print("  權重變化最大的訊號（模型「成長」最多的地方）：" + "、".join(f"{k}({first[k]:+.2f}→{coef.iloc[-1][k]:+.2f})" for k in moved.index))
        out[name] = pnl
        if a.save_model:
            out[f"{name}_coef"] = coef.iloc[-1].to_dict()
    summarize(out["夜盤"] + out["日盤"], "合計")
    if a.save_model:
        Path(a.save_model).write_text(json.dumps({k: v for k, v in out.items() if k.endswith("_coef")},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n最新係數已存到 {a.save_model}")


if __name__ == "__main__":
    main()
