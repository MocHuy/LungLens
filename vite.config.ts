import fs from 'node:fs';
import path from 'node:path';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

/**
 * Lightweight read-only dev middleware that lists locally converted DICOM cases
 * under `derived/<case_id>/` and serves their files to the viewer on localhost.
 * Never exposes `lunglens-samples/` or arbitrary filesystem paths.
 */
function derivedCasesPlugin(): Plugin {
  const derivedRoot = path.resolve(process.cwd(), 'derived');

  type CaseMeta = Record<string, unknown> & {
    caseId: string;
    dataset: 'nsclc' | 'lungdx';
    ctFile: 'ct.nii.gz';
    gtFile: 'gt.nii.gz' | null;
    boxesFile: 'boxes.json' | null;
  };

  // The converter writes a fixed set of plain files inside one immediate
  // case directory. Reject symlinks, nested paths and non-converter output.
  const containedFile = (target: string, isDirectory = false): boolean => {
    try {
      if (fs.realpathSync(derivedRoot) !== derivedRoot) return false;
      const real = fs.realpathSync(target);
      if (real !== target || !real.startsWith(derivedRoot + path.sep)) return false;
      const stat = fs.lstatSync(target);
      return isDirectory ? stat.isDirectory() : stat.isFile();
    } catch {
      return false;
    }
  };

  const readCase = (dir: string): CaseMeta | null => {
    if (!/^(nsclc|lungdx)_[A-Za-z0-9_-]+$/.test(dir)) return null;
    const caseDir = path.join(derivedRoot, dir);
    const metaPath = path.join(caseDir, 'case_meta.json');
    if (!containedFile(caseDir, true) || !containedFile(metaPath)) return null;
    try {
      const meta = JSON.parse(fs.readFileSync(metaPath, 'utf-8')) as CaseMeta;
      if (!meta || typeof meta.caseId !== 'string' ||
          dir !== `${meta.dataset}_${meta.caseId}` ||
          meta.ctFile !== 'ct.nii.gz' ||
          !containedFile(path.join(caseDir, meta.ctFile))) return null;
      if (meta.dataset === 'nsclc') {
        if (meta.gtFile !== 'gt.nii.gz' || meta.boxesFile !== null ||
            !containedFile(path.join(caseDir, meta.gtFile))) return null;
      } else if (meta.dataset === 'lungdx') {
        if (meta.gtFile !== null || meta.boxesFile !== 'boxes.json' ||
            !containedFile(path.join(caseDir, meta.boxesFile))) return null;
      } else {
        return null;
      }
      return meta;
    } catch {
      return null;
    }
  };

  return {
    name: 'lunglens-derived-api',
    configureServer(server) {
      server.middlewares.use('/api/derived', (req, res) => {
        const reply = (status: number, payload: unknown) => {
          res.statusCode = status;
          res.setHeader('Content-Type', 'application/json; charset=utf-8');
          res.setHeader('Cache-Control', 'no-store');
          res.end(JSON.stringify(payload));
        };
        if (req.method !== 'GET') {
          reply(405, { error: 'Method Not Allowed' });
          return;
        }
        let urlPath: string;
        try {
          urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
        } catch {
          reply(400, { error: 'Invalid URL encoding' });
          return;
        }

        if (urlPath === '/' || urlPath === '') {
          let entries: fs.Dirent[];
          try {
            if (fs.realpathSync(derivedRoot) !== derivedRoot) {
              reply(200, { cases: [] });
              return;
            }
            entries = fs.readdirSync(derivedRoot, { withFileTypes: true });
          } catch {
            reply(200, { cases: [] });
            return;
          }
          const cases = entries.filter(e => e.isDirectory()).flatMap(e => {
            const meta = readCase(e.name);
            return meta ? [{ ...meta, dirName: e.name }] : [];
          });
          reply(200, { cases });
          return;
        }

        const parts = urlPath.split('/');
        const dir = parts[1];
        const file = parts[2];
        if (parts.length !== 3 || parts[0] !== '' || !dir || !file) {
          reply(404, { error: 'Not Found' });
          return;
        }
        const meta = readCase(dir);
        if (!meta || !['case_meta.json', meta.ctFile, meta.gtFile, meta.boxesFile].includes(file)) {
          reply(404, { error: 'Not Found' });
          return;
        }
        const fullPath = path.join(derivedRoot, dir, file);
        if (!containedFile(fullPath)) {
          reply(404, { error: 'Not Found' });
          return;
        }
        res.setHeader('Content-Type', file.endsWith('.json') ? 'application/json; charset=utf-8' : 'application/octet-stream');
        res.setHeader('Cache-Control', 'no-store');
        res.setHeader('Content-Length', String(fs.statSync(fullPath).size));
        const stream = fs.createReadStream(fullPath);
        stream.on('error', () => res.destroy());
        stream.pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), derivedCasesPlugin()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    // The explicit middleware above is the only intended HTTP data path.
    // Deny direct Vite static and /@fs access to local medical artifacts.
    fs: {
      deny: ['.env', '.env.*', '*.{crt,pem,key}', '**/.git/**',
        '**/derived/**', '**/lunglens-samples/**', '**/samples/**',
        '**/*.{nii,nii.gz,dcm,dicom,npz,npy,pt,pth,ckpt,onnx,safetensors}'],
    },
    proxy: {
      '/api/inference': { target: 'http://127.0.0.1:8765', changeOrigin: false },
    },
  },
  test: {
    environment: 'node',
    include: ['src/tests/**/*.test.ts'],
  },
});
