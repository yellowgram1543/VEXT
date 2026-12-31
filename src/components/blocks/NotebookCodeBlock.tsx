'use client';

import React, { useState } from 'react';
import { Check, ChevronDown, Code2, Copy, ExternalLink, Terminal } from 'lucide-react';
import RichText from '@/components/RichText';

/**
 * Code that can't run in the browser (PyTorch, JAX). The page shows the code,
 * a link to the notebook, and the real output, hidden until the learner has made a guess.
 */
export interface NotebookCodeData {
  code?: string;
  output?: string;
  notebook?: string;
  cell?: string;
  ask?: string;
}

const REPO = process.env.NEXT_PUBLIC_NOTEBOOK_REPO || 'yellowgram1543/VEXT';
const BRANCH = process.env.NEXT_PUBLIC_NOTEBOOK_BRANCH || 'master';

export const colabUrl = (notebook: string) =>
  `https://colab.research.google.com/github/${REPO}/blob/${BRANCH}/${notebook}`;

export const kaggleUrl = (notebook: string) =>
  `https://kaggle.com/kernels/welcome?src=https://github.com/${REPO}/blob/${BRANCH}/${notebook}`;

export default function NotebookCodeBlock({ title, data }: { title?: string; data?: NotebookCodeData }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const code = data?.code ?? '';
  const notebook = data?.notebook ?? '';

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  const small =
    'px-2.5 py-1 rounded text-xs font-black uppercase tracking-widest flex items-center gap-1.5 transition-colors text-white';

  return (
    <div className="my-8 bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[4px_4px_0px_0px_]">
      <div className="bg-[#330C2F] text-white px-5 py-3 border-b-3 border-brand-dark flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Code2 className="w-4 h-4 text-[#F1D6FF] shrink-0" aria-hidden="true" />
          <span className="text-xs font-black uppercase tracking-widest">
            <RichText text={title || 'Run it in the notebook'} />
          </span>
          {data?.cell && (
            <span className="text-xs font-bold text-white/60 whitespace-nowrap">Cell {data.cell}</span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" onClick={() => void copy()} className={`${small} bg-white/10 hover:bg-white/20`}>
            {copied ? <Check className="w-3 h-3" aria-hidden="true" /> : <Copy className="w-3 h-3" aria-hidden="true" />}
            {copied ? 'Copied' : 'Copy'}
          </button>
          <a
            href={kaggleUrl(notebook)}
            target="_blank"
            rel="noopener noreferrer"
            className={`${small} bg-white/10 hover:bg-white/20`}
          >
            Kaggle <ExternalLink className="w-3 h-3" aria-hidden="true" />
          </a>
          <a
            href={colabUrl(notebook)}
            target="_blank"
            rel="noopener noreferrer"
            className={`${small} bg-[#7B287D] hover:bg-[#933595] border-2 border-white/25`}
          >
            Open in Colab <ExternalLink className="w-3 h-3" aria-hidden="true" />
          </a>
        </div>
      </div>

      <pre className="bg-[#1e1e2f] p-4 text-slate-100 font-code text-xs sm:text-sm leading-relaxed overflow-x-auto">
        <code>{code}</code>
      </pre>

      <div className="bg-[#F1D6FF]/40 border-t-3 border-brand-dark px-5 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="text-sm font-bold text-brand-dark">
          <RichText text={data?.ask || 'What do you think it prints?'} />
        </div>
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          aria-expanded={open}
          className="px-3.5 py-1.5 bg-white border-2 border-brand-dark rounded text-xs font-black uppercase tracking-widest text-brand-dark flex items-center gap-1.5"
        >
          {open ? 'Hide the output' : 'Show the output'}
          <ChevronDown className={`w-3.5 h-3.5 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
        </button>
      </div>

      {open && (
        <div className="p-4 sm:p-5 bg-[#0f0f17] border-t-3 border-brand-dark space-y-3">
          <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-white/45">
            <Terminal className="w-3.5 h-3.5" aria-hidden="true" /> Output
          </div>
          <pre className="text-xs font-code text-green-400 whitespace-pre overflow-x-auto leading-relaxed">{data?.output}</pre>
        </div>
      )}
    </div>
  );
}
