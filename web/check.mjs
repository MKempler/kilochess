// Checks that web/kilochess.js picks the same move as the Python model.
// Usage: node web/check.mjs MODEL.kilo BOARDS.json
// BOARDS.json comes from a Python script that runs the same model on the same boards.
import { readFileSync } from "node:fs";
import { loadModel, evaluate } from "./kilochess.js";

const [file, boardsFile] = process.argv.slice(2);
const buf = readFileSync(file);
const model = loadModel(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
const boards = JSON.parse(readFileSync(boardsFile, "utf8"));
let same = 0, worstScore = 0, worstWin = 0, ms = 0;
const differ = [];
boards.forEach((b, n) => {
  const t = performance.now();
  const { moves, win } = evaluate(model, b.squares, b.castling, b.ep);
  ms += performance.now() - t;
  let best = b.legal[0];
  for (const i of b.legal) if (moves[i] > moves[best]) best = i;
  b.legal.forEach((i, k) => { worstScore = Math.max(worstScore, Math.abs(moves[i] - b.scores[k])); });
  worstWin = Math.max(worstWin, Math.abs(win - b.win));
  if (best === b.best) same++;
  else differ.push(`board ${n}: python ${b.best}, js ${best}, python's gap between its top two ${b.gap.toExponential(2)}`);
});
console.log(`${file}: same move on ${same} of ${boards.length} boards`);
console.log(`largest difference in a move score ${worstScore.toExponential(2)}, in winning chances ${worstWin.toExponential(2)}`);
console.log(`average time per move ${(ms / boards.length).toFixed(1)} ms`);
differ.slice(0, 10).forEach((line) => console.log(line));
