'use client';

import { useState, useCallback } from 'react';

export const PYODIDE_VERSION = '0.26.1';
const PYODIDE_BASE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const PYODIDE_SCRIPT_URL = `${PYODIDE_BASE_URL}pyodide.js`;

const SKLEARN_IMPORT_RE = /\b(?:import\s+sklearn|from\s+sklearn\b)/;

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
let sklearnLoaded = false;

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
  return SKLEARN_IMPORT_RE.test(code);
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
    async (code: string): Promise<{ stdout: string; stderr: string }> => {
      const py = cachedPyodide || (await initPyodide());

      if (!sklearnLoaded && usesSklearn(code)) {
        setIsLoading(true);
        setLoadingMessage('Loading scikit-learn package...');
        try {
          await py.loadPackage(['scikit-learn']);
          sklearnLoaded = true;
        } finally {
          setIsLoading(false);
          setLoadingMessage(null);
        }
      }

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

        return {
          stdout: String(py.runPython('sys.stdout.getvalue()') || ''),
          stderr: String(py.runPython('sys.stderr.getvalue()') || ''),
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
