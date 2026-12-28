// Builds the Rust library and the TypeScript around it into node/dist.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

const folder = import.meta.dirname;
const dist = join(folder, "dist");
const run = (command, args, stdout) =>
  execFileSync(command, args, {
    cwd: dirname(folder),
    encoding: "utf8",
    maxBuffer: 1024 ** 3,
    stdio: ["ignore", stdout, "inherit"],
  });

// Cargo reports where it put the library, which depends on the system and its settings.
const messages = run(
  "cargo",
  ["build", "--release", "--locked", "-p", "memorbit-node", "--message-format=json-render-diagnostics"],
  "pipe",
);
const library = messages
  .split("\n")
  .filter((line) => line.startsWith("{"))
  .map((line) => JSON.parse(line))
  .find((message) => message.reason === "compiler-artifact" && message.target.name === "memorbit_node")
  .filenames.find((name) => /\.(so|dylib|dll)$/.test(name));

rmSync(dist, { recursive: true, force: true });
mkdirSync(dist);
copyFileSync(library, join(dist, "memorbit.node"));

const typescript = createRequire(import.meta.url).resolve("typescript/package.json");
run(process.execPath, [join(dirname(typescript), "bin", "tsc"), "-p", folder], "inherit");
