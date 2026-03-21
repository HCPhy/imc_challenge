(* ::Package:: *)

(* IMCUtils.wl *)

BeginPackage["IMCUtils`"]

ParseSemicolonCSV::usage = "ParseSemicolonCSV[path] reads a semicolon CSV and returns a list of associations.";
LoadRoundData::usage = "LoadRoundData[pricePath, tradePath] loads price/trade data and returns an association.";
PlotPrice::usage = "PlotPrice[data, product] plots timestamp vs mid_price for a product.";
PlotSpread::usage = "PlotSpread[data, product] plots ask-bid spread for a product.";
PlotTrades::usage = "PlotTrades[data, product] plots trade prices over time for a product.";

Begin["`Private`"]

numify[x_] := Which[
   x === "", Missing["NA"],
   True,
   Module[{y = Quiet @ Check[ToExpression[x], x]},
    If[NumberQ[y], y, x]
   ]
];

ParseSemicolonCSV::nofile = "File not found: `1`.";

ParseSemicolonCSV[path_] := Module[{txt, rows, table, header, body},
   If[!FileExistsQ[path],
    Message[ParseSemicolonCSV::nofile, path];
    Return[$Failed];
   ];
   txt = Import[path, "Text"];
   rows = StringSplit[StringTrim[txt], {"\r\n", "\n", "\r"}];
   table = StringSplit[#, ";"] & /@ rows;
   header = table[[1]];
   body = (numify /@ #) & /@ table[[2 ;;]];
   AssociationThread[header, #] & /@ body
];

LoadRoundData[pricePath_, tradePath_] := Module[
   {priceData, tradeData},
   priceData = ParseSemicolonCSV[pricePath];
   tradeData = ParseSemicolonCSV[tradePath];
   If[priceData === $Failed || tradeData === $Failed, Return[$Failed]];
   <|
    "PriceData" -> priceData,
    "TradeData" -> tradeData,
    "PriceByProduct" -> GroupBy[priceData, #["product"] &],
    "TradeByProduct" -> GroupBy[tradeData, #["symbol"] &]
   |>
];

PlotPrice[data_, product_] := Module[{rows},
   rows = Lookup[data["PriceByProduct"], product, {}];
   ListPlot[
    ({#["timestamp"], #["mid_price"]} & /@ rows),
    Frame -> True,
    FrameLabel -> {"timestamp", "mid_price"},
    PlotLabel -> product <> " mid price",
    ImageSize -> Large
   ]
];

PlotSpread[data_, product_] := Module[{rows},
   rows = Lookup[data["PriceByProduct"], product, {}];
   ListPlot[
    ({#["timestamp"], #["ask_price_1"] - #["bid_price_1"]} & /@ rows),
    Frame -> True,
    FrameLabel -> {"timestamp", "spread"},
    PlotLabel -> product <> " spread",
    ImageSize -> Large
   ]
];

PlotTrades[data_, product_] := Module[{rows},
   rows = Lookup[data["TradeByProduct"], product, {}];
   ListPlot[
    ({#["timestamp"], #["price"]} & /@ rows),
    Frame -> True,
    FrameLabel -> {"timestamp", "trade price"},
    PlotLabel -> product <> " trades",
    ImageSize -> Large
   ]
];

End[]
EndPackage[]
