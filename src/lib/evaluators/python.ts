import { spawn } from 'child_process';

export interface PythonResult {
  stdout: string;
  stderr: string;
  error?: string;
}

export function isServerPythonEnabled(): boolean {
  return process.env.ENABLE_SERVER_PYTHON === 'true';
}

function runWithBinary(
  binary: 'python3' | 'python',
  code: string,
  timeoutMs: number
): Promise<{ result: PythonResult; notFound: boolean }> {
  return new Promise((resolve) => {
    const child = spawn(binary, ['-u', '-']); // -u for unbuffered, - to read from stdin

    let stdout = '';
    let stderr = '';
    let isFinished = false;

    const timeout = setTimeout(() => {
      if (!isFinished) {
        child.kill('SIGKILL');
        isFinished = true;
        resolve({
          notFound: false,
          result: {
            stdout,
            stderr,
            error: `Execution timed out after ${timeoutMs}ms`,
          },
        });
      }
    }, timeoutMs);

    child.stdout.on('data', (data: Buffer) => {
      if (stdout.length < 1_000_000) {
        stdout += data.toString();
      }
    });

    child.stderr.on('data', (data: Buffer) => {
      if (stderr.length < 1_000_000) {
        stderr += data.toString();
      }
    });

    child.on('close', (exitCode: number | null) => {
      if (!isFinished) {
        isFinished = true;
        clearTimeout(timeout);
        const isWindowsAliasMissing = process.platform === 'win32' && exitCode === 9009;
        resolve({
          notFound: isWindowsAliasMissing,
          result: {
            stdout,
            stderr,
            error: exitCode !== 0 && exitCode !== null ? `Exited with code ${exitCode}` : undefined,
          },
        });
      }
    });

    child.on('error', (err: NodeJS.ErrnoException) => {
      if (!isFinished) {
        isFinished = true;
        clearTimeout(timeout);
        resolve({
          notFound: err.code === 'ENOENT',
          result: {
            stdout,
            stderr,
            error: err.message,
          },
        });
      }
    });

    try {
      child.stdin.write(code);
      child.stdin.end();
    } catch (err: unknown) {
      if (!isFinished) {
        isFinished = true;
        clearTimeout(timeout);
        const message = err instanceof Error ? err.message : String(err);
        resolve({
          notFound: false,
          result: {
            stdout,
            stderr,
            error: `Failed to write to stdin: ${message}`,
          },
        });
      }
    }
  });
}

/**
 * Executes Python code in a child process with a timeout.
 *
 * SECURITY: Disabled by default. Only runs when ENABLE_SERVER_PYTHON=true.
 * NEVER enable this flag on a public deployment until a real sandbox exists (Phase 4).
 */
export async function runPython(code: string, timeoutMs: number = 5000): Promise<PythonResult> {
  if (!isServerPythonEnabled()) {
    return {
      stdout: '',
      stderr: '',
      error: 'Server-side Python is disabled',
    };
  }

  // Basic sanitization (not a real sandbox; keep ENABLE_SERVER_PYTHON disabled in production).
  const forbidden = ['os', 'sys', 'shutil', 'subprocess', 'socket', 'requests', 'urllib'];
  for (const mod of forbidden) {
    if (
      new RegExp(`\\bimport\\s+${mod}\\b`).test(code) ||
      new RegExp(`\\bfrom\\s+${mod}\\b`).test(code)
    ) {
      return {
        stdout: '',
        stderr: '',
        error: `Security error: Import of '${mod}' is forbidden in this environment.`,
      };
    }
  }

  const firstAttempt = await runWithBinary('python3', code, timeoutMs);
  if (!firstAttempt.notFound) {
    return firstAttempt.result;
  }

  const fallback = await runWithBinary('python', code, timeoutMs);
  return fallback.result;
}
