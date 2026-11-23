#!/usr/bin/env node
/** Render a pansharp-bench result as a standalone HTML page. */

import { readFileSync, writeFileSync } from "node:fs";

type Row = { method: string; psnr: number; psnr_std: number; ssim: number; sam: number; ergas: number; ms: number };
type Result = { size: number; seeds: number[]; rows: Row[]; images: Record<string, string>; self_test: Record<string, number> };

const args = process.argv.slice(2);
const value = (name: string, fallback: string): string => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const result: Result = JSON.parse(readFileSync(value("result", "results.json"), "utf8"));
const out = value("out", "gallery.html");

const rows = result.rows
  .map(
    (row, index) =>
      `<tr><td>${index + 1}</td><td>${row.method}</td><td>${row.psnr.toFixed(2)} <span class="pm">±${row.psnr_std.toFixed(2)}</span></td>` +
      `<td>${row.ssim.toFixed(4)}</td><td>${row.sam.toFixed(2)}</td><td>${row.ergas.toFixed(2)}</td><td>${row.ms.toFixed(0)}</td></tr>`,
  )
  .join("");

const cards = Object.entries(result.images)
  .map(([label, path]) => `<figure><img src="${path}" alt="${label}"><figcaption>${label}</figcaption></figure>`)
  .join("");

const methods = result.rows
  .filter((row) => row.method !== "Bilinear")
  .map(
    (row) =>
      `<figure><img src="media/${row.method.toLowerCase()}.png" alt="${row.method}"><figcaption>${row.method} · ${row.psnr.toFixed(2)} dB</figcaption></figure>`,
  )
  .join("");

writeFileSync(
  out,
  `<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>pansharp-bench</title>
<style>
 body{margin:0;background:#0b1020;color:#e6ecf6;font:15px/1.6 ui-sans-serif,system-ui,sans-serif}
 header{padding:28px 24px;border-bottom:1px solid #26314a}
 h1{margin:0 0 6px;font-size:20px}.sub{color:#8fa0b8;font-size:13px}
 main{padding:22px 24px;max-width:1100px}
 table{border-collapse:collapse;width:100%;margin-bottom:24px}
 th,td{padding:8px 10px;border-bottom:1px solid #26314a;text-align:left}
 th{color:#8fa0b8;font-weight:500}.pm{color:#8fa0b8;font-size:12px}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}
 figure{margin:0;background:#121a2c;border:1px solid #26314a;border-radius:10px;padding:8px}
 img{width:100%;border-radius:6px;display:block}
 figcaption{font-size:12px;color:#8fa0b8;margin-top:6px}
 h2{font-size:13px;color:#8fa0b8;text-transform:uppercase;letter-spacing:.06em;margin:24px 0 10px}
</style></head><body>
<header><h1>pansharp-bench</h1>
<div class="sub">${result.size}×${result.size} synthetic scene · ${result.seeds.length} seeds · Wald protocol · metrics against the high-resolution truth</div></header>
<main>
<h2>Ranking by PSNR</h2>
<table><thead><tr><th>#</th><th>method</th><th>PSNR</th><th>SSIM</th><th>SAM</th><th>ERGAS</th><th>ms</th></tr></thead><tbody>${rows}</tbody></table>
<h2>Reference</h2><div class="grid">${cards}</div>
<h2>Fused results</h2><div class="grid">${methods}</div>
</main></body></html>
`,
  "utf8",
);
console.log(`wrote ${out}`);
