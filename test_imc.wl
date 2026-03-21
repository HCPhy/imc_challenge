Needs["IMCUtils`", "/Users/hanchenliu/Desktop/imc_challenge/util/IMCUtils.wl"];
data = LoadRoundData["/Users/hanchenliu/Desktop/imc_challenge/data/rounds/ROUND_0/prices_round_0_day_-1.csv", "/Users/hanchenliu/Desktop/imc_challenge/data/rounds/ROUND_0/trades_round_0_day_-1.csv"];
plot = PlotOrderBook[data, "TOMATOES", 0];
If[Head[plot] === Graphics, Print["PlotOrderBook success"], Print["PlotOrderBook failed"]];
