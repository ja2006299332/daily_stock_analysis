"""PIKA 演化訓練器：長時間自動搜尋「台指 TX + 小型電子 TE」日盤/夜盤規則組合

原理（汰弱留強的程式版）
  - 一個「基因」= 1~4 條交易腿；每條腿 = 商品 × 時段(日盤/夜盤) × 多空 × 0~2 個條件
  - 每代評分，好的留下繁殖（交配、突變），差的淘汰
  - 適應度 = 訓練期切 3 段，取最差一段的 t 值 × √3 − 複雜度懲罰（每個條件扣 0.3）

防止過度擬合（不偷看考卷）
  - 訓練期 2017-06~2021：演化只看這段
  - 挑選期 2022~2023：從名人堂挑出「訓練、挑選都好」的組合
  - 期末考 2024~：訓練結束後只打開一次；同時回報前 20 名的期末考中位數，判斷是真本事還是運氣
  - 條件只用決策當下已知的資料（日盤：開盤；夜盤：13:44）

用法
  python scripts/xq/pika_evolve.py --tx-sess sess.pkl --te-daily te_daily.csv --minutes 120 --out-dir evo/
  tx-sess 來自 pika_kb.build_sessions；te-daily 為期交所日資料（pika_kb.load_taifex_daily 格式）
  --inst-dir 加入法人期貨未平倉特徵（外資淨部位 z 值、外資/自營商單日變化），資料自 2018-06 起
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pika_kb as kb

TRAIN = ("2017-06-01", "2021-12-31")
VALID = ("2022-01-01", "2023-12-31")
TEST = ("2024-01-01", "2026-12-31")
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# 各時段在決策當下可用的特徵
FEATS = {"day": ["gap", "ret1_prev", "mom10", "volreg_prev", "tdm_left", "wd", "rel_prev"],
         "night": ["gap", "ret1", "mom10_today", "volreg", "close_pos", "tdm_left", "wd", "rel"]}
SYMS = ["TX", "TE"]
ATOM_PENALTY = 0.3


INST_FEATS = ["fi_z", "fi_chg", "dl_chg"]


def inst_features(json_path: Path) -> pd.DataFrame:
    """FinMind TaiwanFuturesInstitutionalInvestors → 法人未平倉特徵。
    盤後約 15:00 才公布，所以日期 D 的資料最早只能在 D+1 使用（shift(1)）。"""
    d = pd.DataFrame(json.loads(json_path.read_text(encoding="utf-8"))["data"])
    d["date"] = pd.to_datetime(d["date"])
    d["net"] = d.long_open_interest_balance_volume - d.short_open_interest_balance_volume
    p = d.pivot_table(index="date", columns="institutional_investors", values="net", aggfunc="sum").sort_index()
    out = pd.DataFrame(index=p.index)
    fi, dl = p["外資"], p["自營商"]
    out["fi_z"] = (fi - fi.rolling(60).mean()) / fi.rolling(60).std()
    out["fi_chg"] = fi.diff() / fi.diff().rolling(60).std()
    out["dl_chg"] = dl.diff() / dl.diff().rolling(60).std()
    return out.shift(1)


def load(tx_sess: Path, te_daily: Path, inst_dir: Path | None = None):
    data = {"TX": pd.read_pickle(tx_sess), "TE": kb.load_taifex_daily(te_daily)}
    idx = data["TX"].index.intersection(data["TE"].index)
    idx = idx[idx >= TRAIN[0]]
    F, Y = {}, {}
    for s, d in data.items():
        F[s] = kb.features(d, None).reindex(idx)
        Y[s] = kb.targets(d).reindex(idx)
    if inst_dir:
        for s in SYMS:
            f = inst_dir / f"fm_{s}.json"
            if f.exists():
                F[s] = F[s].join(inst_features(f).reindex(idx))
        for se in FEATS:
            for c in INST_FEATS:
                if c not in FEATS[se]:
                    FEATS[se].append(c)
    for s, o in [("TE", "TX"), ("TX", "TE")]:  # 相對強弱：自己 10 日報酬 − 對方
        F[s]["rel"] = F[s].mom10_today - F[o].mom10_today
        F[s]["rel_prev"] = F[s].mom10 - F[o].mom10
    return idx, F, Y


class World:
    def __init__(self, idx, F, Y, train=TRAIN, valid=VALID, test=TEST):
        self.idx = idx
        self.tr = (idx >= train[0]) & (idx <= train[1])
        self.va = (idx >= valid[0]) & (idx <= valid[1])
        self.te = (idx >= test[0]) & (idx <= test[1])
        # 訓練期再切 3 段：適應度取最差那段，逼它找「每段都賺」的規則，而不是背某一段
        pos = np.flatnonzero(self.tr)
        self.blocks = [np.isin(np.arange(len(idx)), b) for b in np.array_split(pos, 3)]
        self.F, self.Y = F, Y
        self.thr = {}  # 門檻只用訓練期分位數
        for s in SYMS:
            for sess in FEATS:
                for f in FEATS[sess]:
                    x = F[s][f][self.tr].dropna()
                    self.thr[(s, f)] = [float(x.quantile(q)) for q in QS]
        self.vals = {(s, f): F[s][f].to_numpy(dtype=float) for s in SYMS for f in set(FEATS["day"] + FEATS["night"])}
        self.y = {(s, se): Y[s][se].to_numpy(dtype=float) for s in SYMS for se in ("day", "night")}

    def leg_pnl(self, leg):
        s, se, side, atoms = leg
        y = self.y[(s, se)]
        m = ~np.isnan(y)
        for f, op, qi in atoms:
            v = self.vals[(s, f)]
            t = self.thr[(s, f)][qi]
            m &= (v < t) if op == "<" else (v > t)
        return np.where(m, side * np.nan_to_num(y) - kb.COST_BPS, 0.0), m

    def pnl(self, gene):
        tot = np.zeros(len(self.idx))
        ns = []
        for leg in gene:
            p, m = self.leg_pnl(leg)
            tot += p
            ns.append(int(m[self.tr].sum()))
        return tot, ns


def tstat(x):
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / np.sqrt(len(x)))) if sd > 0 else 0.0


def ratio(x):
    eq = np.cumsum(x)
    mdd = (eq - np.maximum.accumulate(eq)).min()
    return float(eq[-1] / abs(mdd)) if mdd < 0 else float("inf")


def rand_atom(se):
    return (random.choice(FEATS[se]), random.choice("<>"), random.randrange(len(QS)))


def rand_leg():
    se = random.choice(["day", "night"])
    return (random.choice(SYMS), se, random.choice([1, -1]), tuple(rand_atom(se) for _ in range(random.randint(0, 2))))


def rand_gene():
    return tuple(rand_leg() for _ in range(random.randint(1, 3)))


def mutate(g):
    g = list(g)
    i = random.randrange(len(g))
    s, se, side, atoms = g[i]
    atoms = list(atoms)
    r = random.random()
    if r < 0.30 and atoms:
        j = random.randrange(len(atoms))
        f, op, qi = atoms[j]
        atoms[j] = (f, op, min(len(QS) - 1, max(0, qi + random.choice([-1, 1]))))
    elif r < 0.45 and len(atoms) < 2:
        atoms.append(rand_atom(se))
    elif r < 0.55 and atoms:
        atoms.pop(random.randrange(len(atoms)))
    elif r < 0.65 and atoms:
        j = random.randrange(len(atoms))
        atoms[j] = rand_atom(se)
    elif r < 0.72:
        side = -side
    elif r < 0.80:
        s = "TE" if s == "TX" else "TX"
    elif r < 0.90 and len(g) < 4:
        g.append(rand_leg())
    elif len(g) > 1:
        g.pop(i)
        return tuple(g)
    g[i] = (s, se, side, tuple(atoms))
    return tuple(g)


def cross(a, b):
    legs = list(a) + list(b)
    random.shuffle(legs)
    return tuple(legs[:random.randint(1, min(4, len(legs)))])


def fitness(w, g, cache):
    key = tuple(sorted(g))
    if key in cache:
        return cache[key]
    p, ns = w.pnl(g)
    if min(ns) < 40 or len(set(g)) < len(g):  # 每條腿訓練期至少 40 筆，不重複
        f = -9.0
    else:
        f = min(tstat(p[b]) for b in w.blocks) * np.sqrt(3) - ATOM_PENALTY * sum(len(l[3]) for l in g)
    cache[key] = f
    return f


def describe(w, g):
    out = []
    for s, se, side, atoms in g:
        cond = " 且 ".join(f"{f} {op} {w.thr[(s, f)][qi]:.4g}" for f, op, qi in atoms) or "每天"
        out.append(f"{s} {'日盤' if se == 'day' else '夜盤'} {'做多' if side > 0 else '做空'}：{cond}")
    return out


def evolve(w, minutes, pop_n=300, seed=0, log=None):
    random.seed(seed)
    cache, hall = {}, {}
    end = time.time() + minutes * 60
    gen, island = 0, 0
    pop = [rand_gene() for _ in range(pop_n)]
    stale, best_seen = 0, -9
    while time.time() < end:
        sc = [(fitness(w, g, cache), g) for g in pop]
        sc.sort(key=lambda t: -t[0])
        for f, g in sc[:30]:
            hall[tuple(sorted(g))] = f
        if sc[0][0] > best_seen + 1e-6:
            best_seen, stale = sc[0][0], 0
        else:
            stale += 1
        if stale >= 60:  # 停滯就換一個新島嶼重新演化（保留名人堂）
            island += 1
            stale, best_seen = 0, -9
            pop = [rand_gene() for _ in range(pop_n)]
            continue
        elite = [g for _, g in sc[:15]]
        nxt = list(elite)
        while len(nxt) < pop_n:
            a = max(random.sample(sc, 3), key=lambda t: t[0])[1]
            if random.random() < 0.3:
                b = max(random.sample(sc, 3), key=lambda t: t[0])[1]
                c = cross(a, b)
            else:
                c = mutate(a)
            nxt.append(c)
        pop = nxt
        gen += 1
        if log and gen % 50 == 0:
            log.write(f"gen {gen} island {island} best_train_fit {sc[0][0]:.2f} evaluated {len(cache)}\n")
            log.flush()
    return hall, gen, island, len(cache)


def report(w, hall, top=300):
    ranked = sorted(hall.items(), key=lambda t: -t[1])[:top]
    rows = []
    for key, f in ranked:
        p, ns = w.pnl(key)
        rows.append({"gene": key, "fit": f, "t_tr": tstat(p[w.tr]), "t_va": tstat(p[w.va]),
                     "r_tr": ratio(p[w.tr]), "r_va": ratio(p[w.va]), "p": p})
    # 挑選：訓練與挑選期 t 值取小者最大（兩段都要好）
    rows.sort(key=lambda r: -min(r["t_tr"], r["t_va"]))
    return rows


def walk_forward(idx, F, Y, years, minutes_per_year, seeds, top_k, log):
    """逐年前進：每年只用「過去」訓練（最後一年當挑選期），交易下一年。串起來就是真實的樣本外成績。"""
    oos_best, oos_ens, picks = np.zeros(len(idx)), np.zeros(len(idx)), {}
    for yr in years:
        w = World(idx, F, Y, train=(TRAIN[0], f"{yr - 2}-12-31"), valid=(f"{yr - 1}-01-01", f"{yr - 1}-12-31"),
                  test=(f"{yr}-01-01", f"{yr}-12-31"))
        hall = {}
        for sd in range(seeds):
            h, *_ = evolve(w, minutes_per_year / seeds, seed=1000 * yr + sd)
            hall.update(h)
        rows = report(w, hall)
        oos_best[w.te] = rows[0]["p"][w.te]
        oos_ens[w.te] = np.mean([r["p"][w.te] for r in rows[:top_k]], axis=0)  # 前 k 名平均（每條腿 1/k 部位）
        picks[yr] = describe(w, rows[0]["gene"])
        log.write(f"year {yr}: best test t={tstat(rows[0]['p'][w.te]):.2f} ens t={tstat(oos_ens[w.te]):.2f} {picks[yr]}\n")
        log.flush()
    return oos_best, oos_ens, picks


def main():
    ap = argparse.ArgumentParser(description="PIKA 演化訓練器")
    ap.add_argument("--tx-sess", type=Path, required=True)
    ap.add_argument("--te-daily", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--seeds", type=int, default=3, help="獨立重跑次數（時間平分），比較是否得到相似結論")
    ap.add_argument("--out-dir", type=Path, default=Path("pika_evo"))
    ap.add_argument("--walk-forward", default="", help="逐年前進的年份範圍，例如 2020-2026；設定後 --minutes 為每年的訓練時間")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--inst-dir", type=Path, help="含 fm_TX.json / fm_TE.json（FinMind 法人期貨未平倉）的資料夾")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    idx, F, Y = load(a.tx_sess, a.te_daily, a.inst_dir)
    log = open(a.out_dir / "progress.log", "a", encoding="utf-8")
    if a.walk_forward:
        y0, y1 = map(int, a.walk_forward.split("-"))
        years = list(range(y0, y1 + 1))
        ob, oe, picks = walk_forward(idx, F, Y, years, a.minutes, a.seeds, a.top_k, log)
        w = World(idx, F, Y)
        bp = w.leg_pnl(("TE", "night", 1, ()))[0]
        for s in SYMS:
            y, g = w.y[(s, "day")], w.vals[(s, "gap")]
            bp += np.where((g <= -0.005) & ~np.isnan(y), -np.nan_to_num(y) - kb.COST_BPS, 0.0)
        res = {"years": years, "picks": picks, "per_year": {}}
        for yr in years + ["all"]:
            m = (idx >= f"{y0}-01-01") if yr == "all" else ((idx >= f"{yr}-01-01") & (idx <= f"{yr}-12-31"))
            res["per_year"][str(yr)] = {nm: {"t": round(tstat(x[m]), 2), "ratio": round(ratio(x[m]), 2), "sum_bps": round(float(x[m].sum()))}
                                       for nm, x in [("pika_best", ob), ("pika_ensemble", oe), ("v3core", bp)]}
        (a.out_dir / "walk_forward.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(res["per_year"], ensure_ascii=False))
        return
    w = World(idx, F, Y)
    result = {"train": TRAIN, "valid": VALID, "test": TEST, "runs": []}
    # 基準：v3 核心（TE 夜盤每天做多 + TX/TE 跳空低開 0.5% 日盤做空）
    bp = w.leg_pnl(("TE", "night", 1, ()))[0]
    for s in SYMS:
        y = w.y[(s, "day")]
        g = w.vals[(s, "gap")]
        bp += np.where((g <= -0.005) & ~np.isnan(y), -np.nan_to_num(y) - kb.COST_BPS, 0.0)
    result["baseline_v3core"] = {k: {"t": round(tstat(bp[m]), 2), "ratio": round(ratio(bp[m]), 2), "sum_bps": round(float(bp[m].sum()))}
                                 for k, m in [("train", w.tr), ("valid", w.va), ("test", w.te)]}
    for sd in range(a.seeds):
        log.write(f"=== seed {sd} start {time.strftime('%H:%M:%S')}\n")
        hall, gen, isl, nev = evolve(w, a.minutes / a.seeds, seed=sd, log=log)
        rows = report(w, hall)
        best = rows[0]
        p = best["p"]
        top20_test = [tstat(r["p"][w.te]) for r in rows[:20]]
        run = {"seed": sd, "generations": gen, "islands": isl, "evaluated": nev,
               "best_rules": describe(w, best["gene"]), "best_gene": [list(map(str, l)) for l in best["gene"]],
               "best": {k: {"t": round(tstat(p[m]), 2), "ratio": round(ratio(p[m]), 2), "sum_bps": round(float(p[m].sum()))}
                        for k, m in [("train", w.tr), ("valid", w.va), ("test", w.te)]},
               "top20_test_t_median": round(float(np.median(top20_test)), 2),
               "top20_test_t_positive_share": round(float(np.mean(np.array(top20_test) > 0)), 2)}
        result["runs"].append(run)
        (a.out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        log.write(json.dumps(run, ensure_ascii=False) + "\n")
        log.flush()
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
