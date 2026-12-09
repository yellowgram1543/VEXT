'use client';

import { useState, useCallback } from 'react';

export const PYODIDE_VERSION = '0.26.1';
const PYODIDE_BASE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const PYODIDE_SCRIPT_URL = `${PYODIDE_BASE_URL}pyodide.js`;

export const ALLOWED_PYODIDE_PACKAGES = [
  'numpy',
  'scipy',
  'scikit-learn',
  'pandas',
  'matplotlib',
] as const;

export type AllowedPyodidePackage = (typeof ALLOWED_PYODIDE_PACKAGES)[number];

const ALLOWED_PACKAGE_SET = new Set<string>(ALLOWED_PYODIDE_PACKAGES);

const PACKAGE_IMPORT_PATTERNS: Array<{ pkg: AllowedPyodidePackage; re: RegExp }> = [
  { pkg: 'scikit-learn', re: /\b(?:import\s+sklearn|from\s+sklearn\b)/ },
  { pkg: 'scipy', re: /\b(?:import\s+scipy|from\s+scipy\b)/ },
  { pkg: 'pandas', re: /\b(?:import\s+pandas|from\s+pandas\b)/ },
  { pkg: 'matplotlib', re: /\b(?:import\s+matplotlib|from\s+matplotlib\b)/ },
];

interface PyodideInstance {
  loadPackage: (packages: string | string[]) => Promise<void>;
  runPython: (code: string) => unknown;
  runPythonAsync: (code: string) => Promise<unknown>;
}

declare global {
  interface Window {
    loadPyodide?: (config: { indexURL: string }) => Promise<PyodideInstance>;
  }
}

let cachedPyodide: PyodideInstance | null = null;
let initPromise: Promise<PyodideInstance> | null = null;
let scriptPromise: Promise<void> | null = null;
const loadedPackages = new Set<string>(['numpy']);

function injectPyodideScript(): Promise<void> {
  if (typeof window === 'undefined') {
    return Promise.reject(new Error('Pyodide can only run in the browser.'));
  }
  if (typeof window.loadPyodide === 'function') {
    return Promise.resolve();
  }
  if (scriptPromise) return scriptPromise;

  scriptPromise = new Promise<void>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(
      `script[src="${PYODIDE_SCRIPT_URL}"]`
    );
    if (existing) {
      existing.addEventListener('load', () => resolve(), { once: true });
      existing.addEventListener(
        'error',
        () => {
          scriptPromise = null;
          reject(
            new Error(
              'Failed to load Python runtime (Pyodide). Check your internet connection or CDN access.'
            )
          );
        },
        { once: true }
      );
      return;
    }

    const script = document.createElement('script');
    script.src = PYODIDE_SCRIPT_URL;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => {
      script.remove();
      scriptPromise = null;
      reject(
        new Error(
          'Failed to load Python runtime (Pyodide). Check your internet connection or CDN access.'
        )
      );
    };
    document.head.appendChild(script);
  });

  return scriptPromise;
}

export function usesSklearn(code: string): boolean {
  return PACKAGE_IMPORT_PATTERNS[0].re.test(code);
}

export interface PyodideRunOptions {
  packages?: string[];
  capturePlots?: boolean;
}

export interface PyodideRunResult {
  stdout: string;
  stderr: string;
  images?: string[];
}

export function usePyodide() {
  const [pyodide, setPyodide] = useState<PyodideInstance | null>(cachedPyodide);
  const [isLoading, setIsLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const initPyodide = useCallback(async (): Promise<PyodideInstance> => {
    if (cachedPyodide) {
      setPyodide(cachedPyodide);
      return cachedPyodide;
    }

    setIsLoading(true);
    setError(null);
    setLoadingMessage('Loading Python... first time takes ~10 s');

    try {
      if (!initPromise) {
        initPromise = (async () => {
          await injectPyodideScript();
          if (typeof window.loadPyodide !== 'function') {
            throw new Error('Pyodide script loaded, but window.loadPyodide is unavailable.');
          }
          const instance = await window.loadPyodide({ indexURL: PYODIDE_BASE_URL });
          await instance.loadPackage(['numpy']);
          cachedPyodide = instance;
          return instance;
        })().catch((err) => {
          initPromise = null;
          throw err;
        });
      }

      const instance = await initPromise;
      setPyodide(instance);
      return instance;
    } catch (err: unknown) {
      const message =
        err instanceof Error
          ? err.message
          : 'Failed to load Python runtime (Pyodide). Please check your connection and retry.';
      setError(message);
      throw new Error(message);
    } finally {
      setIsLoading(false);
      setLoadingMessage(null);
    }
  }, []);

  const runCode = useCallback(
    async (code: string, options?: PyodideRunOptions): Promise<PyodideRunResult> => {
      const py = cachedPyodide || (await initPyodide());

      const needed = new Set<string>();
      for (const pkg of options?.packages || []) {
        if (ALLOWED_PACKAGE_SET.has(pkg) && !loadedPackages.has(pkg)) {
          needed.add(pkg);
        }
      }
      for (const { pkg, re } of PACKAGE_IMPORT_PATTERNS) {
        if (re.test(code) && !loadedPackages.has(pkg)) {
          needed.add(pkg);
        }
      }

      if (needed.size > 0) {
        const list = Array.from(needed);
        setIsLoading(true);
        setLoadingMessage(`Loading ${list.join(', ')}...`);
        try {
          await py.loadPackage(list);
          list.forEach((p) => loadedPackages.add(p));
        } finally {
          setIsLoading(false);
          setLoadingMessage(null);
        }
      }

      const wantsMatplotlibCapture =
        options?.capturePlots || loadedPackages.has('matplotlib') || /matplotlib/.test(code);

      try {
        py.runPython(`
import sys
import io
if not hasattr(sys, 'stdout_buffer'):
    sys.stdout_buffer = io.StringIO()
    sys.stderr_buffer = io.StringIO()

sys.stdout = sys.stdout_buffer
sys.stderr = sys.stderr_buffer
sys.stdout.truncate(0)
sys.stdout.seek(0)
sys.stderr.truncate(0)
sys.stderr.seek(0)
        `);

        if (wantsMatplotlibCapture && loadedPackages.has('matplotlib')) {
          py.runPython(`
import base64 as _vext_b64
import io as _vext_io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as _vext_plt
_vext_captured_plots = []
def _vext_capture_show(*args, **kwargs):
    for fig_num in _vext_plt.get_fignums():
        fig = _vext_plt.figure(fig_num)
        buf = _vext_io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
        buf.seek(0)
        _vext_captured_plots.append(_vext_b64.b64encode(buf.read()).decode('ascii'))
    _vext_plt.close('all')
_vext_plt.show = _vext_capture_show
          `);
        }

        try {
          await py.runPythonAsync(code);
        } catch (err: unknown) {
          const pythonError = String(py.runPython('sys.stderr.getvalue()') || '');
          const jsMessage = err instanceof Error ? err.message : String(err);
          return {
            stdout: String(py.runPython('sys.stdout.getvalue()') || ''),
            stderr: pythonError || jsMessage,
          };
        }

        let images: string[] | undefined;
        if (wantsMatplotlibCapture && loadedPackages.has('matplotlib')) {
          const rawJson = String(
            py.runPython(`
import json as _vext_json
_vext_json.dumps(_vext_captured_plots)
            `) || '[]'
          );
          const parsed = JSON.parse(rawJson) as string[];
          if (parsed.length > 0) {
            images = parsed.map((b64) => `data:image/png;base64,${b64}`);
          }
        }

        return {
          stdout: String(py.runPython('sys.stdout.getvalue()') || ''),
          stderr: String(py.runPython('sys.stderr.getvalue()') || ''),
          ...(images ? { images } : {}),
        };
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : String(err);
        return { stdout: '', stderr: message };
      }
    },
    [initPyodide]
  );

  const resetKernel = useCallback(async () => {
    const py = cachedPyodide;
    if (!py) return;
    try {
      py.runPython(`
import sys
main = sys.modules['__main__']
for name in list(main.__dict__.keys()):
    if not name.startswith('__') and name not in ['sys', 'io']:
        del main.__dict__[name]
      `);
    } catch (err) {
      console.error('Failed to reset kernel:', err);
    }
  }, []);

  return { pyodide, isLoading, loadingMessage, error, initPyodide, runCode, resetKernel };
}
