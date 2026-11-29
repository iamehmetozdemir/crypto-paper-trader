// test_web.py tarafından çalıştırılır: mumlar ve model girer, özellik ve olasılık çıkar.
import { readFileSync } from "node:fs";
import { computeRows, predict } from "../docs/core.js";

const { candles, decision, model } = JSON.parse(readFileSync(0, "utf-8"));
const rows = computeRows(candles, decision, model);
process.stdout.write(JSON.stringify(rows.map((row) => ({
  coin: row.coin,
  features: model.features.map((name) => row[name]),
  p: predict(model, row),
}))));
