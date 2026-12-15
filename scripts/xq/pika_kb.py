"""PIKA 知識庫：灌入交易知識 → 用資料驗證 → 萃取出可用的知識 → 自動寫成 XQ 程式

流程
  1. 灌入：KNOWLEDGE 清單是「候選知識」，來源包含學術文獻常見的市場異常與過去研究發現。
     每條知識只描述「在什麼條件下」，不預設做多或做空。
  2. 驗證（知識萃取）：把資料切成 3 段時間。第 1 段決定方向，
     第 2、3 段必須同方向、扣成本後仍賺錢，且 t 值 >= 2，才算「已驗證 verified」。
     只有第 2、3 段成立（t >= 2.5）的記為「近期知識 recent」：市場結構改變後才出現，失效風險較高。
     只有第 1 段成立（t >= 2）、後兩段都不賺的記為「已失效 expired」。
  3. 組合：已驗證的知識兩兩組合（AND），用同樣標準再驗一次。
  4. 輸出：knowledge.json（每條知識的證據）＋ 已驗證規則的 XQ 程式片段（.xs）。

不偷看未來
  所有條件只用決策當下已知的資料（日盤：開盤第一根；夜盤：13:44）。
  美股資料只用台灣日期前一個美國交易日的收盤。

用法
  python scripts/xq/pika_kb.py --sql-dir <taiwan-futures-1min-ohlc 目錄> --out-dir out/
  python scripts/xq/pika_kb.py --sess sess.pkl --global global.csv --out-dir out/
  global.csv 欄位：Date,SOX,SPX,VIX,TSM,TWD（可用 yfinance 下載），沒有就跳過美股類知識。
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

COST_BPS = 1.5  # 每筆來回成本（萬分之一），約台指 2 點 / 20000 點，需依實際券商調整


# ---------------------------------------------------------------- 資料
def build_sessions(sql_dir: Path) -> pd.DataFrame:
    """把 TXFR1 1 分 K（PostgreSQL COPY 檔）彙總成每日日盤/夜盤 OHLCV。夜盤歸屬下一個日盤日期。"""
    out = []
    for f in sorted(sql_dir.glob("data_TXFR1_*.sql")):
        lines, on = [], False
        for ln in open(f, encoding="utf-8"):
            if ln.startswith("COPY "):
                on = True
                continue
            if on:
                if ln.startswith("\\."):
                    break
                lines.append(ln)
        d = pd.read_csv(io.StringIO("".join(lines)), sep="\t", header=None,
                        names=["dt", "pid", "o", "h", "l", "c", "v", "td", "syn"], parse_dates=["dt", "td"])
        d = d[d.syn == "f"].sort_values("dt")
        t = d.dt.dt.hour * 100 + d.dt.dt.minute
        res = []
        for part, p in [(d[(t >= 845) & (t <= 1344)], "d_"), (d[(t >= 1500) | (t < 500)], "n_")]:
            g = part.groupby("td")
            res.append(pd.DataFrame({p + "o": g.o.first(), p + "h": g.h.max(), p + "l": g.l.min(),
                                     p + "c": g.c.last(), p + "v": g.v.sum(), p + "n": g.o.size()}))
        day = d[(t >= 845) & (t <= 1344)]
        entry = day.groupby("td").nth(1).set_index("td").o.rename("d_e")  # 第 2 根開盤進場
        # 盤中切點價格（盤中動能知識用）：09:15 時的價格、13:14 時的價格
        seg = pd.DataFrame({"p0915": day[t[day.index] <= 914].groupby("td").c.last(),
                            "p1314": day[t[day.index] <= 1313].groupby("td").c.last()})
        out.append(res[0].join(entry).join(seg).join(res[1], how="left"))
    s = pd.concat(out).sort_index()
    return s[s.d_n >= 200]


def load_taifex_daily(csv: Path) -> pd.DataFrame:
    """期交所日資料（欄位 date,o_D,h_D,l_D,c_D,c_N,contract）轉成與 build_sessions 相同欄位。
    沒有 1 分 K：日盤進場價用開盤價，沒有成交量與盤中切點（盤中類知識自動跳過）。"""
    t = pd.read_csv(csv, index_col=0, parse_dates=True).sort_index()
    s = pd.DataFrame({"d_o": t.o_D, "d_h": t.h_D, "d_l": t.l_D, "d_c": t.c_D, "d_e": t.o_D,
                      "d_v": np.nan, "n_c": t.get("c_N"), "contract": t.get("contract")}, index=t.index)
    return s.dropna(subset=["d_o", "d_c"])


def features(s: pd.DataFrame, g: pd.DataFrame | None) -> pd.DataFrame:
    f = pd.DataFrame(index=s.index)
    prev_close = s.d_c.shift(1)
    last_px = s.n_c.fillna(s.d_c.shift(1))  # 開盤前最後價格：有夜盤用夜盤收，否則昨收
    f["gap"] = s.d_o / last_px - 1
    f["ret1"] = s.d_c / prev_close - 1  # 當天日盤報酬（夜盤決策可用）
    f["ret1_prev"] = f.ret1.shift(1)  # 昨天（日盤決策可用）
    if "p0915" in s:
        f["first30"] = s.p0915 / s.d_o - 1          # 開盤 30 分鐘報酬
        f["mid"] = s.p1314 / s.p0915 - 1            # 09:15 → 13:14
        f["day_to_1314"] = s.p1314 / s.d_o - 1
    f["mom10"] = s.d_c.shift(1) / s.d_c.shift(11) - 1
    f["mom10_today"] = s.d_c / s.d_c.shift(10) - 1
    tr = pd.concat([s.d_h, prev_close], axis=1).max(axis=1) - pd.concat([s.d_l, prev_close], axis=1).min(axis=1)
    atrp = tr.rolling(20).mean() / s.d_c
    f["volreg"] = atrp / atrp.rolling(250, min_periods=120).median()
    f["volreg_prev"] = f.volreg.shift(1)
    f["vsurge"] = s.d_v / s.d_v.rolling(20).mean()
    f["close_pos"] = (s.d_c - s.d_l) / (s.d_h - s.d_l).replace(0, np.nan)
    idx = s.index.to_series()
    f["wd"] = idx.dt.weekday
    f["next_gap_days"] = (idx.shift(-1) - idx).dt.days  # 交易日曆可事先得知
    ym = idx.dt.to_period("M")
    f["tdm"] = ym.groupby(ym).cumcount() + 1
    f["tdm_left"] = ym.groupby(ym).transform("size") - f.tdm
    third_wed = idx.apply(lambda d: d.replace(day=1) + pd.Timedelta(days=(2 - d.replace(day=1).weekday()) % 7 + 14))
    f["settle"] = idx == third_wed
    f["pre_settle"] = f.settle.shift(-1, fill_value=False)
    if g is not None:
        g = g.sort_index()
        us = g.reindex(g.index.union(s.index)).ffill()
        lag = us.shift(1).reindex(s.index)  # 台灣日期 D 只用 D 之前的美國收盤
        lag2 = us.shift(1).reindex(s.index.map(lambda d: d - pd.Timedelta(days=1)))
        lag2.index = s.index
        for c in ["SOX", "SPX", "TSM"]:
            if c in g:
                f[f"us_{c}"] = g[c].pct_change().reindex(g.index.union(s.index)).shift(1).ffill().reindex(s.index)
        if "VIX" in g:
            f["vix"] = lag["VIX"]
        if "TWD" in g:
            f["twd5"] = (g["TWD"].reindex(g.index.union(s.index)).ffill() / g["TWD"].reindex(g.index.union(s.index)).ffill().shift(5) - 1).shift(1).reindex(s.index)
    return f


def targets(s: pd.DataFrame) -> pd.DataFrame:
    # 用 %報酬（萬分之一）而非點數，2001 年和 2026 年指數差 5 倍，點數不能直接比
    night = (s.n_c.shift(-1) / s.d_c - 1) * 1e4
    if "contract" in s:  # 換月日前後合約不同，夜盤報酬不可比
        night = night.where(s.contract.shift(-1) == s.contract)
    return pd.DataFrame({"day": (s.d_c / s.d_e - 1) * 1e4,                       # 日盤：第 2 根開盤進 → 13:44 收
                         "night": night,  # 夜盤：13:44 進 → 隔天 04:59 出
                         "last30": (s.d_c / s.p1314 - 1) * 1e4 if "p1314" in s else np.nan}, index=s.index)  # 13:14 進 → 13:44 出  # 夜盤：13:44 進 → 隔天 04:59 出


# ---------------------------------------------------------------- 灌入的知識
# (id, 來源, 適用時段, 條件函式, XQ 條件寫法 或 None=XQ 不易取得)
def K(f):
    return [
        ("first30_up", "盤中動能（Gao 等 2018）：開盤 30 分漲", "last30", lambda: f.get("first30", np.nan) > 0, "p915 > dayOpen"),
        ("first30_dn", "盤中動能：開盤 30 分跌", "last30", lambda: f.get("first30", np.nan) < 0, "p915 < dayOpen"),
        ("first30_up5", "盤中動能：開盤 30 分大漲 0.5%", "last30", lambda: f.get("first30", np.nan) >= 0.005, "p915 >= dayOpen*1.005"),
        ("first30_dn5", "盤中動能：開盤 30 分大跌 0.5%", "last30", lambda: f.get("first30", np.nan) <= -0.005, "p915 <= dayOpen*0.995"),
        ("mid_up", "盤中動能：09:15→13:14 漲", "last30", lambda: f.get("mid", np.nan) > 0, "Close > p915"),
        ("mid_dn", "盤中動能：09:15→13:14 跌", "last30", lambda: f.get("mid", np.nan) < 0, "Close < p915"),
        ("day_up1", "盤中動能：開盤到 13:14 漲 1%", "last30", lambda: f.get("day_to_1314", np.nan) >= 0.01, "Close >= dayOpen*1.01"),
        ("day_dn1", "盤中動能：開盤到 13:14 跌 1%", "last30", lambda: f.get("day_to_1314", np.nan) <= -0.01, "Close <= dayOpen*0.99"),
        ("gap_dn_05_l", "大跳空低開後尾盤", "last30", lambda: f.gap <= -0.005, "dayOpen <= nightClose*(1-0.005)"),
        ("gap_up_05_l", "大跳空高開後尾盤", "last30", lambda: f.gap >= 0.005, "dayOpen >= nightClose*(1+0.005)"),
        ("always", "基準", "both", lambda: pd.Series(True, index=f.index), "true"),
        ("gap_dn_05", "研究發現：大跳空低開", "day", lambda: f.gap <= -0.005, "Open <= nightClose*(1-0.005)"),
        ("gap_up_05", "跳空高開（反向對照）", "day", lambda: f.gap >= 0.005, "Open >= nightClose*(1+0.005)"),
        ("gap_small", "小跳空", "day", lambda: f.gap.abs() < 0.002, "AbsValue(Open/nightClose-1) < 0.002"),
        ("prev_dn_15", "短期反轉（Lehmann 1990）", "day", lambda: f.ret1_prev <= -0.015, "GetField(\"Close\",\"D\")[1]/GetField(\"Close\",\"D\")[2]-1 <= -0.015"),
        ("prev_up_15", "短期反轉（對照）", "day", lambda: f.ret1_prev >= 0.015, "GetField(\"Close\",\"D\")[1]/GetField(\"Close\",\"D\")[2]-1 >= 0.015"),
        ("today_dn_15", "收盤大跌後夜盤", "night", lambda: f.ret1 <= -0.015, "Close/GetField(\"Close\",\"D\")[1]-1 <= -0.015"),
        ("today_up_15", "收盤大漲後夜盤", "night", lambda: f.ret1 >= 0.015, "Close/GetField(\"Close\",\"D\")[1]-1 >= 0.015"),
        ("mom_pos", "時間序列動能（Moskowitz 2012）", "day", lambda: f.mom10 > 0, "GetField(\"Close\",\"D\")[1] > GetField(\"Close\",\"D\")[11]"),
        ("mom_neg", "時間序列動能（空方）", "day", lambda: f.mom10 < 0, "GetField(\"Close\",\"D\")[1] < GetField(\"Close\",\"D\")[11]"),
        ("mom_pos_n", "動能（夜盤）", "night", lambda: f.mom10_today > 0, "Close > GetField(\"Close\",\"D\")[10]"),
        ("mom_neg_n", "動能空方（夜盤）", "night", lambda: f.mom10_today < 0, "Close < GetField(\"Close\",\"D\")[10]"),
        ("vol_high", "高波動狀態", "day", lambda: f.volreg_prev > 1.3, None),
        ("vol_low", "低波動狀態", "day", lambda: f.volreg_prev < 0.8, None),
        ("vol_high_n", "高波動狀態（夜盤）", "night", lambda: f.volreg > 1.3, None),
        ("vol_low_n", "低波動狀態（夜盤）", "night", lambda: f.volreg < 0.8, None),
        ("vsurge_n", "爆量後夜盤", "night", lambda: f.vsurge > 1.8, "Volume > 1.8*Average(GetField(\"Volume\",\"D\"),20)"),
        ("close_high_n", "收在高點附近", "night", lambda: f.close_pos >= 0.9, None),
        ("close_low_n", "收在低點附近", "night", lambda: f.close_pos <= 0.1, None),
        ("monday", "星期效應（週一）", "day", lambda: f.wd == 0, "DayOfWeek(Date)=1"),
        ("friday", "星期效應（週五）", "day", lambda: f.wd == 4, "DayOfWeek(Date)=5"),
        ("fri_night", "週五夜盤跨週末", "night", lambda: f.wd == 4, "DayOfWeek(Date)=5"),
        ("pre_holiday", "長假前（Ariel 1990）", "night", lambda: f.next_gap_days >= 4, None),
        ("tom_start", "月初效應（Ariel 1987）", "day", lambda: f.tdm <= 3, None),
        ("tom_end", "月底最後 3 天", "both", lambda: f.tdm_left <= 2, None),
        ("settle", "結算日", "day", lambda: f.settle, None),
        ("pre_settle", "結算前一天", "both", lambda: f.pre_settle, None),
        ("sox_up2", "費半大漲（美股領先）", "day", lambda: f.get("us_SOX", np.nan) >= 0.02, None),
        ("sox_dn2", "費半大跌（美股領先）", "day", lambda: f.get("us_SOX", np.nan) <= -0.02, None),
        ("tsm_up2", "台積電 ADR 大漲", "day", lambda: f.get("us_TSM", np.nan) >= 0.02, None),
        ("tsm_dn2", "台積電 ADR 大跌", "day", lambda: f.get("us_TSM", np.nan) <= -0.02, None),
        ("vix_high", "VIX > 30 恐慌", "both", lambda: f.get("vix", np.nan) > 30, None),
        ("twd_weak", "台幣 5 日貶 > 0.5%（外資流出）", "both", lambda: f.get("twd5", np.nan) > 0.005, None),
        ("twd_strong", "台幣 5 日升 > 0.5%（外資流入）", "both", lambda: f.get("twd5", np.nan) < -0.005, None),
    ]


# ---------------------------------------------------------------- 驗證
def periods(session):
    if session in ("day", "last30"):
        return [("2001", "2010"), ("2011", "2018"), ("2019", "2026")]
    return [("2017", "2020"), ("2021", "2023"), ("2024", "2026")]


def evaluate(pnl: pd.Series, mask: pd.Series, session: str, min_n=30):
    m = mask.fillna(False).astype(bool) & pnl.notna()
    x = pnl[m]
    if len(x) < 3 * min_n:
        return None
    ps = periods(session)
    seg = [x[a:b] for a, b in ps]
    if min(len(s) for s in seg) < min_n:
        return None
    side = 1 if seg[0].mean() > 0 else -1                    # 方向只用第 1 段決定
    net = [side * s - COST_BPS for s in seg]
    later = pd.concat(net[1:])
    t_later = later.mean() / (later.std(ddof=1) / np.sqrt(len(later))) if later.std() > 0 else 0
    pf = lambda s: s[s > 0].sum() / -s[s < 0].sum() if (s < 0).any() else np.inf
    ok = all(n.mean() > 0 for n in net) and t_later >= 2
    # 近期才出現的規律：第 2、3 段同方向且顯著（方向改由第 2 段決定），代表市場結構改變後的新知識
    side2 = 1 if seg[1].mean() > 0 else -1
    rec = [side2 * s_ - COST_BPS for s_ in seg[1:]]
    r23 = pd.concat(rec)
    t_rec = r23.mean() / (r23.std(ddof=1) / np.sqrt(len(r23))) if r23.std() > 0 else 0
    recent = (not ok) and all(n.mean() > 0 for n in rec) and t_rec >= 2.5
    if recent:
        side, net, t_later = side2, [side2 * s_ - COST_BPS for s_ in seg], t_rec
    weak = all(n.mean() > 0 for n in net[1:]) and not ok and not recent
    # 失效知識：早期顯著有效（t >= 2），後面兩段都不賺 → 記下來，避免以後再被當成新發現
    t1 = net[0].mean() / (net[0].std(ddof=1) / np.sqrt(len(net[0]))) if net[0].std() > 0 else 0
    expired = (not ok) and (not recent) and t1 >= 2 and all(n.mean() <= 0 for n in net[1:])
    return {"side": "long" if side > 0 else "short",
            "verdict": "verified" if ok else ("recent" if recent else ("expired" if expired else ("weak" if weak else "rejected"))),
            "t_out": round(float(t_later), 2),
            "periods": [{"range": f"{a}-{b}", "n": int(len(n)), "avg_bps": round(float(n.mean()), 1), "pf": round(float(pf(n)), 2)}
                        for (a, b), n in zip(ps, net)]}


XS_TEMPLATE = """// PIKA 自動產生：{name}
// 知識來源：{src}
// 驗證：{evidence}
// 使用前請先在 XQ 回測確認；1 分 K、台指期
input: Lots(1);
var: nightClose(0), dayOpen(0), p915(0);
// K 棒時間慣例（開始或結束時間）需在 XQ 確認
if Time >= 150000 or Time < 50000 then nightClose = Close;
if Time = 084500 then dayOpen = Open;
if Time = 091400 then p915 = Close;
{body}
"""


def to_xs(name, src, session, side, conds, evidence):
    cond = " and ".join(f"({c})" for c in conds)
    order = "Buy" if side == "long" else "SellShort"
    exit_ = "Sell" if side == "long" else "BuyToCover"
    if session == "last30":
        body = (f"if Time = 131400 and Position = 0 and {cond} then {order}(Lots);\n"
                f"if Time = 134400 and Position <> 0 then {exit_}(Lots);")
    elif session == "day":
        body = (f"if Time = 084600 and Position = 0 and {cond} then {order}(Lots);\n"
                f"if Time = 134400 and Position <> 0 then {exit_}(Lots);")
    else:
        body = (f"if Time = 134300 and Position = 0 and {cond} then {order}(Lots);\n"
                f"if Time = 045900 and Position <> 0 then {exit_}(Lots);")
    return XS_TEMPLATE.format(name=name, src=src, evidence=evidence, body=body)


def ratio(x: pd.Series) -> float:
    eq = x.cumsum()
    mdd = (eq - eq.cummax()).min()
    return x.sum() / abs(mdd) if mdd < 0 else np.inf


def tstat(x: pd.Series) -> float:
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std() > 0 else 0.0


def portfolio_select(items, y, disc=("2017-06", "2022-12"), test=("2023-01", "2026-12"), min_gain=0.05):
    """組合層級的汰弱留強：在發現期一條一條加入「能讓組合 t 值變好」的知識，再到測試期驗收（看 t 值與 淨利/最大回撤）。
    單一規則不賺、但能在組合裡避險的知識，也會被選上。"""
    legs = {}
    for b in items:
        if b["id"].startswith("always@day"):
            continue
        sd = 1 if b["side"] == "long" else -1
        pnl = (sd * y[b["session"]] - COST_BPS).where(b["mask"].fillna(False).astype(bool)).fillna(0)
        legs[b["id"]] = pnl
    D = pd.DataFrame(legs)
    Dd, Dt = D[disc[0]:disc[1]], D[test[0]:test[1]]
    # 方向在發現期重新決定（只用發現期）
    for c in D:
        if Dd[c].sum() < 0:
            D[c] = (-(D[c] + COST_BPS) - COST_BPS).where(D[c] != 0, 0)
    Dd, Dt = D[disc[0]:disc[1]], D[test[0]:test[1]]
    chosen, cur = [], None
    while True:
        # 目標用每日組合損益的 t 值：獎勵「穩定、次數多」，避免只挑到少數幾筆運氣好的規則
        best, best_r = None, (tstat(Dd[chosen].sum(axis=1)) if chosen else 0)
        for c in D:
            if c in chosen:
                continue
            r = tstat(Dd[chosen + [c]].sum(axis=1))
            if r > best_r * (1 + min_gain):
                best, best_r = c, r
        if best is None or len(chosen) >= 8:
            break
        chosen.append(best)
    out = {"chosen": chosen, "disc": disc, "test": test}
    if chosen:
        for lab, X in [("disc", Dd), ("test", Dt)]:
            x = X[chosen].sum(axis=1)
            out[lab + "_ratio"] = round(float(ratio(x)), 2)
            out[lab + "_t"] = round(float(tstat(x)), 2)
            out[lab + "_sum_bps"] = round(float(x.sum()), 0)
        for lab, X in [("disc", Dd), ("test", Dt)]:
            out[lab + "_each"] = {c: round(float(ratio(X[c])), 2) for c in chosen}
    return out


def main():
    ap = argparse.ArgumentParser(description="PIKA 知識庫：灌入、驗證、萃取、輸出 XQ")
    ap.add_argument("--sql-dir", type=Path)
    ap.add_argument("--sess", type=Path, help="已彙總的日盤/夜盤 pickle（build_sessions 輸出）")
    ap.add_argument("--taifex-daily", type=Path, help="期交所日資料 CSV（例如小型電子 TE），取代 1 分 K")
    ap.add_argument("--global", dest="glob", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("pika_out"))
    ap.add_argument("--portfolio", action="store_true", help="組合層級汰弱留強（發現期 2017-06~2022，測試期 2023~）")
    a = ap.parse_args()
    if a.taifex_daily:
        s = load_taifex_daily(a.taifex_daily)
    else:
        s = pd.read_pickle(a.sess) if a.sess else build_sessions(a.sql_dir)
    g = pd.read_csv(a.glob, index_col=0, parse_dates=True) if a.glob else None
    f = features(s, g)
    y = targets(s)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    base = []
    for kid, src, sess, fn, xs in K(f):
        for se in (["day", "night"] if sess == "both" else [sess]):
            if se not in y or y[se].isna().all():
                continue
            r = evaluate(y[se], fn(), se)
            if r:
                base.append({"id": f"{kid}@{se}", "src": src, "session": se, "xs": [xs] if xs else None, "mask": fn(), **r})
    combos = []
    good = [b for b in base if b["verdict"] in ("verified", "recent", "weak") and not b["id"].startswith("always")]
    for i, p in enumerate(good):
        for q in good[i + 1:]:
            if p["session"] != q["session"]:
                continue
            r = evaluate(y[p["session"]], p["mask"] & q["mask"], p["session"])
            if r and r["verdict"] in ("verified", "recent"):
                xs = p["xs"] + q["xs"] if p["xs"] and q["xs"] else None
                combos.append({"id": f"{p['id']} & {q['id']}", "src": f"{p['src']} + {q['src']}", "session": p["session"], "xs": xs, **r})

    allk = base + combos
    ntest = len(base) + sum(1 for i, p in enumerate(good) for q in good[i + 1:] if p["session"] == q["session"])
    kb = [{k: v for k, v in b.items() if k != "mask"} for b in allk]
    (a.out_dir / "knowledge.json").write_text(json.dumps({"tests": ntest, "cost_bps": COST_BPS, "items": kb}, ensure_ascii=False, indent=1), encoding="utf-8")

    ver = sorted([b for b in allk if b["verdict"] in ("verified", "recent")], key=lambda b: (b["verdict"] != "verified", -b["t_out"]))
    n_xs = 0
    for b in ver:
        if b["xs"]:
            ev = b["verdict"] + "; " + "; ".join(f"{p['range']} n={p['n']} 平均{p['avg_bps']}萬分之一 PF{p['pf']}" for p in b["periods"])
            name = b["id"].replace(" & ", "__").replace("@", "_")
            (a.out_dir / f"pika_{name}.xs").write_text(to_xs(b["id"], b["src"], b["session"], b["side"], b["xs"], ev), encoding="utf-8")
            n_xs += 1
    if a.portfolio:
        pf = portfolio_select(base, y)
        (a.out_dir / "portfolio.json").write_text(json.dumps(pf, ensure_ascii=False, indent=1), encoding="utf-8")
        print("組合選出：", pf["chosen"])
        if pf["chosen"]:
            print(f"  發現期 比值 {pf['disc_ratio']} t={pf['disc_t']}（總和 {pf['disc_sum_bps']:.0f} 萬分之一）→ 測試期 比值 {pf['test_ratio']} t={pf['test_t']}（總和 {pf['test_sum_bps']:.0f}）")
            print("  單獨比值 發現/測試：", {c: (pf['disc_each'][c], pf['test_each'][c]) for c in pf['chosen']})
    exp = [b["id"] for b in allk if b["verdict"] == "expired"]
    if exp:
        print("已失效的知識（早期有效、近年無效）：", ", ".join(exp))
    print(f"測試 {ntest} 條，已驗證 {len(ver)} 條（輸出 XQ {n_xs} 支），隨機情況下預期誤判約 {ntest*0.025*0.25:.1f} 條")
    for b in ver[:25]:
        print(f"  {b['id']:38s} {b['side']:5s} {b['verdict']:8s} t={b['t_out']:5.2f} " + " | ".join(f"{p['n']}筆 {p['avg_bps']:+.1f}" for p in b["periods"]) + ("" if b["xs"] else "  (XQ需另寫)"))


if __name__ == "__main__":
    main()
