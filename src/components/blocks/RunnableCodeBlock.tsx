'use client';

import React, { useState } from 'react';
import { Play, RotateCcw, Terminal, Loader2, Code2, Info } from 'lucide-react';
import RichText from '@/components/RichText';
import { usePyodide, type PyodideRunResult } from '@/hooks/usePyodide';

export interface RunnableCodeData {
  code?: string;
  editable?: boolean;
  packages?: string[];
  expectedOutput?: string;
}

export default function RunnableCodeBlock({
  title,
  data,
}: {
  title?: string;
  data?: RunnableCodeData;
}) {
  const initialCode = data?.code ?? '';
  const editable = data?.editable !== false;
  const packages = Array.isArray(data?.packages) ? data.packages : ['numpy'];
  const expectedOutput = data?.expectedOutput;

  const [code, setCode] = useState(initialCode);
  const [running, setRunning] = useState(false);
  const [output, setOutput] = useState<PyodideRunResult | null>(null);

  const { runCode, isLoading, loadingMessage, error } = usePyodide();

  const handleRun = async () => {
    setRunning(true);
    try {
      const res = await runCode(code, {
        packages,
        capturePlots: packages.includes('matplotlib') || /matplotlib/.test(code),
      });
      setOutput(res);
    } catch (err) {
      setOutput({
        stdout: '',
        stderr: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setRunning(false);
    }
  };

  const handleReset = () => {
    setCode(initialCode);
    setOutput(null);
  };

  const outputDiffers =
    Boolean(expectedOutput) &&
    Boolean(output) &&
    !output?.stderr &&
    (output?.stdout ?? '').trim() !== (expectedOutput ?? '').trim();

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[6px_6px_0px_0px_#330C2F]">
      <div className="bg-[#330C2F] text-white px-5 py-3 border-b-3 border-brand-dark flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Code2 className="w-4 h-4 text-[#F1D6FF] shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-widest">
            <RichText text={title || 'Try It in Python'} />
          </span>
        </div>
        <div className="flex items-center gap-2">
          {editable && (
            <button
              type="button"
              onClick={handleReset}
              aria-label="Reset code"
              className="px-2.5 py-1 bg-white/10 hover:bg-white/20 text-white rounded text-[10px] font-black uppercase tracking-widest flex items-center gap-1 transition-colors"
            >
              <RotateCcw className="w-3 h-3" aria-hidden="true" /> Reset
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleRun()}
            disabled={running}
            className="px-3.5 py-1 bg-[#7B287D] hover:bg-[#933595] text-white border-2 border-white/25 rounded text-[10px] font-black uppercase tracking-widest flex items-center gap-1.5 disabled:opacity-50 transition-colors"
          >
            {running ? (
              <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
            ) : (
              <Play className="w-3 h-3 fill-white" aria-hidden="true" />
            )}
            {running ? 'Running...' : 'Run'}
          </button>
        </div>
      </div>

      <div className="bg-[#1e1e2f] p-4">
        {editable ? (
          <textarea
            value={code}
            onChange={(e) => setCode(e.target.value)}
            aria-label={title || 'Runnable Python code'}
            spellCheck={false}
            rows={Math.max(4, Math.min(18, code.split('\n').length + 1))}
            className="w-full bg-transparent text-slate-100 font-code text-xs sm:text-sm leading-relaxed focus:outline-none resize-y"
          />
        ) : (
          <pre className="text-slate-100 font-code text-xs sm:text-sm leading-relaxed overflow-x-auto">
            <code>{code}</code>
          </pre>
        )}
      </div>

      {(isLoading || error || output) && (
        <div className="p-4 sm:p-5 bg-[#0f0f17] text-slate-100 border-t-3 border-brand-dark space-y-3">
          <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest text-white/45">
            <Terminal className="w-3.5 h-3.5" aria-hidden="true" /> Output
          </div>

          {isLoading && (
            <div className="flex items-center gap-2 text-xs font-bold text-[#A7C7E7]">
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
              <span>{loadingMessage || 'Loading Python runtime...'}</span>
            </div>
          )}

          {error && (
            <pre className="text-xs font-code text-red-400 whitespace-pre-wrap">{error}</pre>
          )}

          {output?.stdout && (
            <pre className="text-xs font-code text-green-400 whitespace-pre-wrap leading-relaxed">
              {output.stdout}
            </pre>
          )}

          {output?.stderr && (
            <pre className="text-xs font-code text-red-400 whitespace-pre-wrap leading-relaxed">
              {output.stderr}
            </pre>
          )}

          {output && !output.stdout && !output.stderr && (!output.images || output.images.length === 0) && (
            <p className="text-xs font-code text-white/40 italic">
              Executed with no output.
            </p>
          )}

          {output?.images && output.images.length > 0 && (
            <div className="space-y-3 pt-2">
              {output.images.map((src, idx) => (
                <div key={idx} className="bg-white p-2 rounded-neo-sm border-2 border-brand-dark inline-block max-w-full">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={src}
                    alt={`Matplotlib figure ${idx + 1}`}
                    className="max-w-full h-auto rounded"
                  />
                </div>
              ))}
            </div>
          )}

          {outputDiffers && (
            <div className="p-3 bg-[#A7C7E7]/20 border border-[#A7C7E7]/40 rounded text-xs font-bold text-[#A7C7E7] flex items-center gap-2">
              <Info className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Your output differs from the original. That&apos;s fine, you&apos;re experimenting.</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
