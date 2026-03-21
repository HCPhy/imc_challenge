(* ::Package:: *)

numify[x_]:=Which[x==="",Missing["NA"],True,Module[{y=Quiet@Check[ToExpression[x],x]},If[NumberQ[y],y,x]]];
parseSemicolonCSV[path_]:=Module[{txt,rows,table,header,body},txt=Import[path,"Text"];
rows=StringSplit[StringTrim[txt],{"\r\n","\n","\r"}];
table=StringSplit[#,";"]&/@rows;
header=table[[1]];
body=numify/@#&/@table[[2;;]];
AssociationThread[header,#]&/@body];






priceData=parseSemicolonCSV["Desktop/imc_challenge/rounds/round0/data/prices_round_0_day_-2.csv"];
tradeData=parseSemicolonCSV["Desktop/imc_challenge/rounds/round0/data/trades_round_0_day_-2.csv"];




