(* ::Package:: *)

(* IMCUtils.wl *)

BeginPackage["IMCUtils`"]

ParseSemicolonCSV::usage = 
  "ParseSemicolonCSV[path] reads a semicolon CSV and returns a list of associations.";

LoadRoundData::usage = 
  "LoadRoundData[pricePath, tradePath] loads price/trade data and returns an association.";

PlotPrice::usage = 
  "PlotPrice[data, product] plots timestamp vs mid_price for a product.";

PlotSpread::usage = 
  "PlotSpread[data, product] plots ask-bid spread for a product.";

PlotTrades::usage = 
  "PlotTrades[data, product] plots trade prices over time for a product.";

PlotOrderBook::usage = 
  "PlotOrderBook[data, product, t] plots the quoted order book snapshot at timestamp t. PlotOrderBook[data, product] opens an interactive view over timestamps.";

BookShapeByMidOffset::usage = 
  "BookShapeByMidOffset[data, product] accumulates quoted bid/ask volume by price offset from mid.";

PlotBookShapeByMidOffset::usage = 
  "PlotBookShapeByMidOffset[data, product] plots the accumulated quoted depth profile around the mid price.";

NormalizedBookShapeByMidOffset::usage = 
  "NormalizedBookShapeByMidOffset[data, product] returns normalized bid/ask volume distributions by price offset from mid.";

PlotNormalizedBookShapeByMidOffset::usage = 
  "PlotNormalizedBookShapeByMidOffset[data, product] plots normalized quoted depth profile around the mid price.";

BookShapeByTickOffset::usage = 
  "BookShapeByTickOffset[data, product, tick] accumulates quoted bid/ask volume by tick offset from mid.";

PlotBookShapeByTickOffset::usage = 
  "PlotBookShapeByTickOffset[data, product, tick] plots the accumulated quoted depth profile in tick coordinates.";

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
  If[! FileExistsQ[path],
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
  
  If[priceData === $Failed || tradeData === $Failed,
    Return[$Failed]
  ];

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

PlotOrderBook[data_, product_, t_] := Module[
  {rows, row, bids, asks},
  
  rows = Lookup[data["PriceByProduct"], product, {}];
  row = SelectFirst[rows, #["timestamp"] == t &, Missing["NotFound"]];
  
  If[MissingQ[row],
    Return[$Failed]
  ];

  bids = Select[
    Table[
      {
        row["bid_price_" <> ToString[i]],
        row["bid_volume_" <> ToString[i]]
      },
      {i, 3}
    ],
    FreeQ[#, _Missing] &
  ];

  asks = Select[
    Table[
      {
        row["ask_price_" <> ToString[i]],
        Abs[row["ask_volume_" <> ToString[i]]]
      },
      {i, 3}
    ],
    FreeQ[#, _Missing] &
  ];

  ListPlot[
    {bids, asks},
    PlotStyle -> {
      Directive[Darker[Green], PointSize[Large]],
      Directive[Red, PointSize[Large]]
    },
    Filling -> Axis,
    PlotLegends -> {"Bids", "Asks"},
    Frame -> True,
    FrameLabel -> {"Price", "Volume"},
    PlotLabel -> product <> " Order Book at t = " <> ToString[t],
    GridLines -> Automatic,
    ImageSize -> Large
  ]
];

PlotOrderBook[data_, product_] := Module[
  {timestamps},
  
  timestamps = Lookup[Lookup[data["PriceByProduct"], product, {}], "timestamp", {}];
  
  If[timestamps === {},
    Return[$Failed]
  ];
  
  timestamps = DeleteDuplicates @ Sort @ timestamps;

  Manipulate[
    PlotOrderBook[data, product, t],
    {{t, First[timestamps], "Timestamp"}, timestamps}
  ]
];

BookShapeByMidOffset[data_, product_] := Module[
  {rows, bidPairs, askPairs, bidAssoc, askAssoc},
  
  rows = Lookup[data["PriceByProduct"], product, {}];
  
  If[rows === {},
    Return[$Failed]
  ];

  bidPairs = Flatten[
    Table[
      With[
        {
          p = row["bid_price_" <> ToString[i]],
          v = row["bid_volume_" <> ToString[i]],
          m = row["mid_price"]
        },
        If[FreeQ[{p, v, m}, _Missing],
          {p - m, v},
          Nothing
        ]
      ],
      {row, rows}, {i, 3}
    ],
    1
  ];

  askPairs = Flatten[
    Table[
      With[
        {
          p = row["ask_price_" <> ToString[i]],
          v = row["ask_volume_" <> ToString[i]],
          m = row["mid_price"]
        },
        If[FreeQ[{p, v, m}, _Missing],
          {p - m, Abs[v]},
          Nothing
        ]
      ],
      {row, rows}, {i, 3}
    ],
    1
  ];

  bidAssoc = Merge[Rule @@@ bidPairs, Total];
  askAssoc = Merge[Rule @@@ askPairs, Total];

  <|
    "Product" -> product,
    "BidByOffset" -> bidAssoc,
    "AskByOffset" -> askAssoc
  |>
];

PlotBookShapeByMidOffset[data_, product_] := Module[
  {shape, bidData, askData},
  
  shape = BookShapeByMidOffset[data, product];
  
  If[shape === $Failed,
    Return[$Failed]
  ];

  bidData = SortBy[Normal[shape["BidByOffset"]], First];
  askData = SortBy[Normal[shape["AskByOffset"]], First];

  ListPlot[
    {bidData, askData},
    Joined -> True,
    PlotStyle -> {
      Directive[Darker[Green], Thick],
      Directive[Red, Thick]
    },
    PlotLegends -> {"Bids", "Asks"},
    Frame -> True,
    FrameLabel -> {"price - mid", "accumulated volume"},
    PlotLabel -> product <> " accumulated book shape around mid",
    GridLines -> Automatic,
    ImageSize -> Large
  ]
];

NormalizedBookShapeByMidOffset[data_, product_] := Module[
  {shape, bidAssoc, askAssoc, bidTotal, askTotal},
  
  shape = BookShapeByMidOffset[data, product];
  
  If[shape === $Failed,
    Return[$Failed]
  ];

  bidAssoc = shape["BidByOffset"];
  askAssoc = shape["AskByOffset"];

  bidTotal = Total[Values[bidAssoc]];
  askTotal = Total[Values[askAssoc]];

  <|
    "Product" -> product,
    "BidByOffset" -> If[bidTotal > 0, bidAssoc/bidTotal, bidAssoc],
    "AskByOffset" -> If[askTotal > 0, askAssoc/askTotal, askAssoc]
  |>
];

PlotNormalizedBookShapeByMidOffset[data_, product_] := Module[
  {shape, bidData, askData},
  
  shape = NormalizedBookShapeByMidOffset[data, product];
  
  If[shape === $Failed,
    Return[$Failed]
  ];

  bidData = SortBy[Normal[shape["BidByOffset"]], First];
  askData = SortBy[Normal[shape["AskByOffset"]], First];

  ListPlot[
    {bidData, askData},
    Joined -> True,
    PlotStyle -> {
      Directive[Darker[Green], Thick],
      Directive[Red, Thick]
    },
    PlotLegends -> {"Bids", "Asks"},
    Frame -> True,
    FrameLabel -> {"price - mid", "normalized volume share"},
    PlotLabel -> product <> " normalized book shape around mid",
    GridLines -> Automatic,
    ImageSize -> Large
  ]
];

BookShapeByTickOffset[data_, product_, tick_: 1] := Module[
  {rows, bidPairs, askPairs, bidAssoc, askAssoc},
  
  rows = Lookup[data["PriceByProduct"], product, {}];
  
  If[rows === {},
    Return[$Failed]
  ];

  bidPairs = Flatten[
    Table[
      With[
        {
          p = row["bid_price_" <> ToString[i]],
          v = row["bid_volume_" <> ToString[i]],
          m = row["mid_price"]
        },
        If[FreeQ[{p, v, m}, _Missing],
          {Round[(p - m)/tick], v},
          Nothing
        ]
      ],
      {row, rows}, {i, 3}
    ],
    1
  ];

  askPairs = Flatten[
    Table[
      With[
        {
          p = row["ask_price_" <> ToString[i]],
          v = row["ask_volume_" <> ToString[i]],
          m = row["mid_price"]
        },
        If[FreeQ[{p, v, m}, _Missing],
          {Round[(p - m)/tick], Abs[v]},
          Nothing
        ]
      ],
      {row, rows}, {i, 3}
    ],
    1
  ];

  bidAssoc = Merge[Rule @@@ bidPairs, Total];
  askAssoc = Merge[Rule @@@ askPairs, Total];

  <|
    "Product" -> product,
    "TickSize" -> tick,
    "BidByOffset" -> bidAssoc,
    "AskByOffset" -> askAssoc
  |>
];

PlotBookShapeByTickOffset[data_, product_, tick_: 1] := Module[
  {shape, bidData, askData},
  
  shape = BookShapeByTickOffset[data, product, tick];
  
  If[shape === $Failed,
    Return[$Failed]
  ];

  bidData = SortBy[Normal[shape["BidByOffset"]], First];
  askData = SortBy[Normal[shape["AskByOffset"]], First];

  ListPlot[
    {bidData, askData},
    Joined -> True,
    PlotStyle -> {
      Directive[Darker[Green], Thick],
      Directive[Red, Thick]
    },
    PlotLegends -> {"Bids", "Asks"},
    Frame -> True,
    FrameLabel -> {"ticks from mid", "accumulated volume"},
    PlotLabel -> product <> " accumulated book shape in tick coordinates",
    GridLines -> Automatic,
    ImageSize -> Large
  ]
];

End[]
EndPackage[]