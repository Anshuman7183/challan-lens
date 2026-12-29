/* A small web server for the browser tests: node serve.js ../../_site 4173
Python's own server refuses connections when several browsers ask for many files at the same moment. */
import { createReadStream, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";

const [folder, port] = [resolve(process.argv[2]), Number(process.argv[3])];
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".gz": "application/gzip" };

createServer((ask, answer) => {
  const path = normalize(decodeURIComponent(new URL(ask.url, "http://localhost").pathname)), file = join(folder, path.endsWith("/") || path.endsWith("\\") ? `${path}index.html` : path);
  const found = file.startsWith(folder) && statSync(file, { throwIfNoEntry: false });
  if (!found || !found.isFile()) return answer.writeHead(404).end("Not found");
  answer.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream", "Content-Length": found.size, "Cache-Control": "max-age=600" });
  createReadStream(file).pipe(answer);
}).listen(port, "localhost");
