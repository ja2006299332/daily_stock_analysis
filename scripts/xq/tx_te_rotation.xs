// ============================================================
// 台指期 / 電子期 汰弱留強組合（同一支腳本，分別掛在 FITX*1.TF 與 FITE*1.TF）
// 研究依據：期交所 TX、TE 近月「日盤 / 夜盤」開高低收（Python 模擬，夜盤停損用夜盤最低價近似）
//   參數用 2020~2022 選，2023~2025、2026 驗證；成本每邊 128 元、無滑價（同截圖設定）
//   2020/01/02~2026/01/02 兩商品合計：淨利 35,231,199、最大回撤 -1,625,390
//     淨利/回撤 21.7、獲利因子 1.53（截圖：21.1、1.42）
//   ※ 口數四捨五入方式不同時，比值落在 18~21.7；加每邊 1 檔滑價約 18；2026 樣本外比值 4.0
//   ※ 最大回撤金額遠大於截圖（因為平均 5 口大台 + 4 口電子），比較的是「效率」不是金額
//
// 規則（每天）
//  A. 13:44：本商品與另一商品比 10 日日盤漲幅，本商品較強且 10 日漲 → 夜盤做多
//     口數 = 2 × RiskBudget ÷ (20 日平均日振幅 × 每點價值)，至少 1 口
//     夜盤價格 <= 進場價 × (1 - StopPct%) → 停損；否則 04:59 平倉
//  B. 08:45 開盤：若 開盤 <= 夜盤收盤 × (1 - GapPct%) → 放空，13:44 平倉
//     口數 = RiskBudget ÷ (20 日平均日振幅 × 每點價值)
//
// 執行：頻率 1 分鐘、含夜盤。TX 掛 FITX*1.TF（OtherSymbol 填 FITE*1.TF），TE 反過來
// 需在 XQ 驗證：GetSymbolField 函數名稱與參數、BigPointValue、K 棒 Time 是開始或結束時間
// ============================================================
input: OtherSymbol("FITE*1.TF", "比較強弱的另一商品"), RiskBudget(200000, "每口風險預算(元)"),
       LookbackDays(10, "強弱比較天數"), StopPct(0.6, "夜盤停損%"), GapPct(0.5, "跳空做空門檻%");
var: intrabarpersist nightEntry(0), intrabarpersist nightClose(0), intrabarpersist dayOpened(false),
     intrabarpersist inNight(false), atr(0), myRet(0), otherRet(0), lots(0), i(0);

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

// --- 13:44：平日盤空單；決定夜盤多單（汰弱留強：只做較強的商品）
if Time = 134400 then begin
    myRet = Close / GetField("Close", "D")[LookbackDays] - 1;
    otherRet = GetSymbolField(OtherSymbol, "Close", "D") / GetSymbolField(OtherSymbol, "Close", "D")[LookbackDays] - 1;
    if myRet > 0 and myRet >= otherRet and atr > 0 then begin
        lots = MaxList(1, Round(2 * RiskBudget / (atr * BigPointValue), 0));
        SetPosition(lots, MARKET);
        nightEntry = Close;
    end else if Position <> 0 then
        SetPosition(0, MARKET);
end;
