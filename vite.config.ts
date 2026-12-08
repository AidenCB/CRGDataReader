import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';

const root = dirname(fileURLToPath(import.meta.url));
const PY_SRC = resolve(root, 'python/crg_climate');
const PY_PUBLIC = resolve(root, 'public/python/crg_climate');

/**
 * Keeps python/crg_climate/ as the single source of truth for the engine:
 * the .py files are mirrored into public/python/crg_climate/ (so Vite serves
 * them in dev and copies them into dist/), together with a manifest listing
 * the files and a content hash the worker uses for cache busting.
 */
function crgPythonEngine(): Plugin {
  const sync = () => {
    const files = readdirSync(PY_SRC).filter((f) => f.endsWith('.py')).sort();
    rmSync(PY_PUBLIC, { recursive: true, force: true });
    mkdirSync(PY_PUBLIC, { recursive: true });
    const hash = createHash('sha256');
    for (const f of files) {
      copyFileSync(join(PY_SRC, f), join(PY_PUBLIC, f));
      hash.update(f).update(readFileSync(join(PY_SRC, f)));
    }
    const manifest = { package: 'crg_climate', files, version: hash.digest('hex').slice(0, 12) };
    writeFileSync(join(PY_PUBLIC, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  };
  return {
    name: 'crg-python-engine',
    buildStart() {
      sync();
    },
    configureServer(server) {
      sync();
      server.watcher.add(PY_SRC);
      server.watcher.on('change', (file) => {
        if (file.startsWith(PY_SRC) && file.endsWith('.py')) {
          sync();
          server.ws.send({ type: 'full-reload' });
        }
      });
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), crgPythonEngine()],
  worker: { format: 'es' },
  build: {
    target: 'es2022',
    outDir: 'dist',
    chunkSizeWarningLimit: 5000,
  },
});
