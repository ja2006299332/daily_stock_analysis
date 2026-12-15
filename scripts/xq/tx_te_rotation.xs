// ============================================================
// 台指 / 電子 汰弱留強 + 日曆過濾（同一支腳本，掛兩個商品）
//   小型電子期連續月（代碼需在 XQ 確認）：EnableNight = true，OtherSymbol 填 FIMTX*1.TF
//   小台 FIMTX*1.TF：EnableNight = false（只做日盤跳空空單），OtherSymbol 不用
//   （改用大台 FITX*1.TF / 電子期 FITE*1.TF 時，RiskBudget 改約 230000）
//
// 研究依據（Python 模擬，期交所日盤/夜盤開高低收；台指部分另用 1 分 K 驗證）
//   2020/01/02~2026/01/02，兩商品合計，RiskBudget 35000，手續費每口每邊 60 元（需查證）
//                      淨利        最大回撤   淨利/回撤  獲利因子
//     無滑價          4,845,606   -192,764     25.1      1.79
//     每邊 1 檔滑價    4,527,306   -198,514     22.8      1.73
//     截圖            4,224,200   -199,800     21.1      1.42
//   分段（含滑價）：2020~2022 比值 11.1、2023~2025 比值 14.2；2026 比值 2.6、獲利因子 1.42
//   ※ 手續費改每邊 80 元 + 滑價：比值 21.1，與截圖打平
//   ※ 參數敏感：LookbackDays 改 5 或 20，比值掉到 10~15（獲利因子仍 1.4~1.7）
//   ※ 日曆過濾、去掉台指夜盤是看過 2020~2025 資料後決定的，只有 2026 是乾淨樣本外
//
// 規則（每天）
//  A.（EnableNight）13:44：電子 10 日漲幅 > 0 且 > 台指 10 日漲幅（電子較強才做）
//     今天不是週五、日期 < 當月天數 - 4 → 夜盤做多
//     口數 = 2 × RiskBudget ÷ (20 日平均日振幅 × 每點價值)；跌破進場價 × (1 - 0.6%) 停損；04:59 平倉
//  B. 日盤第一根：開盤 <= 夜盤收盤 × (1 - 0.5%) → 放空，13:44 平倉
//     口數 = RiskBudget ÷ (20 日平均日振幅 × 每點價值)
//
// 執行：頻率 1 分鐘、含夜盤
// 需在 XQ 確認：GetSymbolField、DayOfWeek（週五=5？）、DayOfMonth、Month、Year、Mod、
//              BigPointValue、K 棒 Time 是開始或結束時間、小型電子期商品代碼
// ============================================================
input: EnableNight(true, "做夜盤多單"), OtherSymbol("FIMTX*1.TF", "比較強弱的另一商品"), RiskBudget(35000, "每口風險預算(元)"),
       LookbackDays(10, "強弱比較天數"), StopPct(0.6, "夜盤停損%"), GapPct(0.5, "跳空做空門檻%"),
       UseCalendar(true, "日曆過濾");
var: intrabarpersist nightEntry(0), intrabarpersist nightClose(0), intrabarpersist dayOpened(false),
     intrabarpersist inNight(false), atr(0), myRet(0), otherRet(0), lots(0), i(0),
     mDays(0), yy(0), mm(0), calOK(true);

// 20 日平均日振幅（日 K 含夜盤）
atr = 0;
for i = 1 to 20 begin atr = atr + GetField("High", "D")[i] - GetField("Low", "D")[i]; end;
atr = atr / 20;

// --- 夜盤：停損、04:59 平倉
if Time >= 150000 or Time < 050000 then begin
    inNight = true;
    dayOpened = false;
    nightClose = Close;
    if Position > 0 and Close <= nightEntry * (1 - StopPct / 100) then SetPosition(0, MARKET);
    if Time = 045900 and Position > 0 then SetPosition(0, MARKET);
end;

// --- 日盤第一根：跳空向下放空
if Time >= 084500 and Time < 134500 and not dayOpened then begin
    dayOpened = true;
    if inNight and nightClose > 0 and Position = 0 and atr > 0
       and Open <= nightClose * (1 - GapPct / 100) then begin
        lots = MaxList(1, Round(RiskBudget / (atr * BigPointValue), 0));
        SetPosition(-lots, MARKET);
    end;
    inNight = false;
end;

// --- 13:44：平日盤空單；決定夜盤多單
if Time = 134400 then begin
    // 當月天數
    yy = Year(Date); mm = Month(Date);
    if mm = 2 then begin
        if (Mod(yy, 4) = 0 and Mod(yy, 100) <> 0) or Mod(yy, 400) = 0 then mDays = 29 else mDays = 28;
    end else if mm = 4 or mm = 6 or mm = 9 or mm = 11 then mDays = 30
    else mDays = 31;
    calOK = (not UseCalendar) or (DayOfWeek(Date) <> 5 and DayOfMonth(Date) < mDays - 4);

    myRet = Close / GetField("Close", "D")[LookbackDays] - 1;
    if EnableNight then otherRet = GetSymbolField(OtherSymbol, "Close", "D") / GetSymbolField(OtherSymbol, "Close", "D")[LookbackDays] - 1;
    if EnableNight and calOK and myRet > 0 and myRet > otherRet and atr > 0 then begin
        lots = MaxList(1, Round(2 * RiskBudget / (atr * BigPointValue), 0));
        SetPosition(lots, MARKET);
        nightEntry = Close;
    end else if Position <> 0 then
        SetPosition(0, MARKET);
end;
