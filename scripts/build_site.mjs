import { build } from 'esbuild';
import { mkdir, copyFile, cp, readFile, writeFile, rm } from 'node:fs/promises';
import { createHash } from 'node:crypto';

const staticFiles = new Set(['index.html', 'upload.html', 'about.html', 'challenge.html', 'research.html', 'research-history.html', 'style.css', 'showcase.js',
  'challenge.js', 'study.json', 'performance.js', 'performance.css', 'fret-process.js', 'fret-process.css', 'browser-core.mjs',
  'studio-shell.css', 'studio-activities.css', 'studio-research.css', 'studio-room.webp']);
for (const name of ['model.json', 'studio-model.json']) {
  let descriptor;
  try { descriptor = await readFile(`web/${name}`, 'utf8'); }
  catch (error) {
    if (name === 'studio-model.json' && error.code === 'ENOENT') continue;
    throw error;
  }
  const model = JSON.parse(descriptor);
  if (!/^[\w-]+\.onnx$/.test(model.file)) throw Error(`Invalid browser graph in ${name}`);
  const bytes = await readFile(`web/${model.file}`);
  if (createHash('sha256').update(bytes).digest('hex') !== model.onnx_sha256) throw Error(`Browser graph checksum differs in ${name}`);
  staticFiles.add(name);
  staticFiles.add(model.file);
}
await rm('dist', { recursive: true, force: true });
await mkdir('dist/runtime', { recursive: true });
for (const name of staticFiles) await copyFile(`web/${name}`, `dist/${name}`);
await cp('web/demo-media', 'dist/demo-media', {recursive:true, filter: src => !/performance-grip\.(jpg|mp4)$/.test(src)});
for (const name of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) await copyFile(`node_modules/onnxruntime-web/dist/${name}`, `dist/runtime/${name}`);
await copyFile('node_modules/onnxruntime-web/dist/ort.wasm.min.js', 'dist/runtime/ort.wasm.min.js');
await copyFile('web/ONNXRUNTIME-LICENSE', 'dist/runtime/LICENSE');
const csp = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self' blob:; object-src 'none'; base-uri 'self'";
for (const page of ['index.html', 'upload.html']) {
  const html = await readFile(`dist/${page}`, 'utf8');
  await writeFile(`dist/${page}`, html.replace('<meta charset="utf-8">', `<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${csp}">`).replace('<script src="/app.js" defer>', '<script src="/runtime/ort.wasm.min.js" defer></script><script src="/app.js" defer>'));
}
await build({ entryPoints: ['web/hosted.js'], outfile: 'dist/app.js', bundle: true, minify: true, target: 'es2022' });
