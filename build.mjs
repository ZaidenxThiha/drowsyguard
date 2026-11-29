import { createHash } from "node:crypto";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { build } from "esbuild";

const output = new URL("./dist/", import.meta.url);
await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
await build({
  entryPoints: ["src/app.js"],
  bundle: true,
  format: "esm",
  target: ["es2022"],
  outfile: "dist/src/app.js",
  minify: true,
});
await Promise.all([
  ...["styles.css", "assets", "vendor/chart", "test_videos/portrait.mp4"].map((path) =>
    cp(new URL(path, import.meta.url), new URL(path, output), { recursive: true }),
  ),
  cp("node_modules/@mediapipe/tasks-vision/wasm", "dist/wasm", { recursive: true }),
]);
let html = await readFile(new URL("./index.html", import.meta.url), "utf8");
for (const path of ["styles.css", "src/app.js"]) {
  const contents = await readFile(new URL(path, output));
  const revision = createHash("sha256").update(contents).digest("hex").slice(0, 12);
  html = html.replaceAll(`"./${path}"`, `"./${path}?v=${revision}"`);
}
await writeFile(new URL("index.html", output), html);
console.log("Static site built in dist/");
