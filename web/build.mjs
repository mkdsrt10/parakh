// Builds docs/index.html (the hosted demo) from the template and benchmark outputs.
// Usage: node web/build.mjs [replay.json] [summary.json]
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const replayPath = process.argv[2] ?? path.join(root, "benchmark/results/demo_replay.json");
const summaryPath = process.argv[3] ?? path.join(root, "benchmark/results/summary.json");
const replay = JSON.parse(await fs.readFile(replayPath, "utf8"));
const summary = JSON.parse(await fs.readFile(summaryPath, "utf8"));

// Presentation labels for the replay. The scenario names are illustrative; the data is public.
Object.assign(replay, {
  lineTag: "Machining shop · 400 machine runs · this week (illustrative)",
  lineLabel: "Machining shop, 400 machine runs this week",
  idLabel: "Run",
});
const order = ["aps", "ai4i", "secom"];
const names = { aps: "Scania truck air system", ai4i: "AI4I 2020 milling process", secom: "SECOM semiconductor line" };
summary.datasets.sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
for (const ds of summary.datasets) ds.name = names[ds.key] ?? ds.name;
summary.reading = await fs.readFile(path.join(root, "web/reading.html"), "utf8").catch(() => "");

const embed = value => JSON.stringify(value).replaceAll("<", "\\u003c");
const template = await fs.readFile(path.join(root, "web/app.template.html"), "utf8");
const html = template.replace("__REPLAY__", () => embed(replay)).replace("__SUMMARY__", () => embed(summary));
await fs.mkdir(path.join(root, "docs/sample"), { recursive: true });
await fs.writeFile(path.join(root, "docs/index.html"), html);
for (const name of ["history.csv", "today.csv"]) {
  await fs.copyFile(path.join(root, "sample_data", name), path.join(root, "docs/sample", name)).catch(() => {});
}
console.log(`docs/index.html written (${(html.length / 1024).toFixed(0)} KB)`);
