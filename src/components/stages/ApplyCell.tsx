'use client';

import React, { useState } from 'react';
import {
  CheckCircle2,
  XCircle,
  Loader2,
  FileText,
  Code2,
  ShieldAlert,
  Terminal,
  ArrowRight,
  ArrowLeft,
  Zap,
  Target,
  Lightbulb,
  Play,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { usePyodide } from '@/hooks/usePyodide';
import RichText from '@/components/RichText';

interface MilestoneInput {
  id: string;
  title: string;
  description: string;
}

interface MilestoneState extends MilestoneInput {
  status: 'pending' | 'running' | 'passed' | 'failed';
  error?: string;
}

interface ApplyCellProps {
  topicId?: string;
  instruction?: string;
  initialCode?: string;
  onComplete?: () => void;
  milestones?: MilestoneInput[];
}

const DEFAULT_STARTER_CODE = `# Implement your solution here\nimport numpy as np\n\ndef solve():\n    pass`;
const MIN_REFLECTION_CHARS = 50;

export default function ApplyCell({
  topicId,
  instruction = 'Apply your knowledge to solve a real-world problem.',
  initialCode,
  onComplete,
  milestones: providedMilestones,
}: ApplyCellProps) {
  const [step, setStep] = useState<0 | 1 | 2 | 3>(0); // 0: Design, 1: Code, 2: Gauntlet, 3: Postmortem
  const [designDoc, setDesignDoc] = useState({
    strategy: '',
    metric: 'Accuracy',
    cleaning: '',
  });
  const [code, setCode] = useState(initialCode || DEFAULT_STARTER_CODE);
  const [reflection, setReflection] = useState('');

  const [savingDesign, setSavingDesign] = useState(false);
  const [runningCode, setRunningCode] = useState(false);
  const [codeOutput, setCodeOutput] = useState<{ stdout: string; stderr: string } | null>(null);
  const [milestones, setMilestones] = useState<MilestoneState[]>(() =>
    (providedMilestones || []).map((m) => ({ ...m, status: 'pending' }))
  );

  const [gauntletStatus, setGauntletStatus] = useState<'idle' | 'running' | 'completed'>('idle');
  const [passedCount, setPassedCount] = useState(0);
  const [totalCount, setTotalCount] = useState(milestones.length);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const {
    runCode,
    resetKernel,
    isLoading: pyodideLoading,
    loadingMessage: pyodideLoadingMessage,
    error: pyodideError,
  } = usePyodide();

  const startImplementation = async () => {
    if (designDoc.strategy.trim().length < 5) return;
    setSavingDesign(true);
    try {
      if (topicId) {
        await fetch('/api/apply/result', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            chapterId: topicId,
            kind: 'design',
            designDoc,
          }),
        });
      }
      setStep(1);
    } finally {
      setSavingDesign(false);
    }
  };

  const handleRunCode = async () => {
    setRunningCode(true);
    try {
      await resetKernel();
      const result = await runCode(code);
      setCodeOutput(result);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setCodeOutput({ stdout: '', stderr: msg });
    } finally {
      setRunningCode(false);
    }
  };

  const runGauntlet = async () => {
    setGauntletStatus('running');
    setSubmitError(null);

    try {
      let suiteTests = '';
      const milestoneTestMap = new Map<string, string>();

      if (topicId) {
        const res = await fetch('/api/apply/tests', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ chapterId: topicId }),
        });
        const data = (await res.json().catch(() => ({}))) as {
          tests?: string;
          milestones?: Array<{ id: string; tests?: string }>;
        };
        suiteTests = typeof data.tests === 'string' ? data.tests : '';
        for (const m of data.milestones || []) {
          if (typeof m.tests === 'string' && m.tests.trim()) {
            milestoneTestMap.set(m.id, m.tests);
          }
        }
      }

      await resetKernel();
      const baseRun = await runCode(code);
      setCodeOutput(baseRun);

      if (baseRun.stderr) {
        setMilestones((prev) =>
          prev.map((m) => ({ ...m, status: 'failed', error: baseRun.stderr }))
        );
        setPassedCount(0);
        setTotalCount(milestones.length);
        setGauntletStatus('completed');
        return;
      }

      const updated: MilestoneState[] = [];
      let passed = 0;

      for (const m of milestones) {
        setMilestones((prev) =>
          prev.map((item) => (item.id === m.id ? { ...item, status: 'running', error: undefined } : item))
        );

        const snippet = milestoneTestMap.get(m.id) || suiteTests;
        if (!snippet.trim()) {
          updated.push({ ...m, status: 'passed' });
          passed += 1;
          continue;
        }

        const testRun = await runCode(snippet);
        if (testRun.stderr) {
          updated.push({ ...m, status: 'failed', error: testRun.stderr });
        } else {
          updated.push({ ...m, status: 'passed' });
          passed += 1;
        }
      }

      setMilestones(updated);
      setPassedCount(passed);
      setTotalCount(updated.length);
      setGauntletStatus('completed');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setMilestones((prev) => prev.map((m) => ({ ...m, status: 'failed', error: msg })));
      setPassedCount(0);
      setTotalCount(milestones.length);
      setGauntletStatus('completed');
    }
  };

  const allMilestonesPassed =
    milestones.length === 0 || (gauntletStatus === 'completed' && passedCount === milestones.length);

  const handleFinalizeApply = async () => {
    if (reflection.trim().length < MIN_REFLECTION_CHARS) return;
    setSubmitting(true);
    setSubmitError(null);

    try {
      if (topicId) {
        const milestoneResults = milestones.map((m) => ({ [m.id]: m.status === 'passed' }));
        const res = await fetch('/api/apply/result', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            chapterId: topicId,
            milestoneResults,
            reflection: reflection.trim(),
            code,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          setSubmitError(data.error || 'Could not record Apply results.');
          return;
        }
      }

      onComplete?.();
    } catch {
      setSubmitError('Network error while submitting Apply results.');
    } finally {
      setSubmitting(false);
    }
  };

  const robustnessPercent =
    totalCount > 0 ? Math.round((passedCount / totalCount) * 100) : 100;

  return (
    <div className="flex flex-col gap-8">
      <div className="bg-white border-3 border-brand-dark rounded-neo overflow-hidden shadow-[12px_12px_0px_0px_#330C2F]">
        {/* Header / Stepper */}
        <div className="bg-[#A7C7E7] px-8 py-4 border-b-3 border-brand-dark flex justify-between items-center">
          <div className="flex items-center gap-6">
            {[
              { id: 0, label: 'Design', icon: FileText },
              { id: 1, label: 'Code', icon: Code2 },
              { id: 2, label: 'Gauntlet', icon: ShieldAlert },
              { id: 3, label: 'Postmortem', icon: Target },
            ].map((s) => (
              <div
                key={s.id}
                className={cn(
                  'flex items-center gap-2 transition-all',
                  step === s.id ? 'opacity-100 scale-110' : 'opacity-30'
                )}
              >
                <s.icon className="w-4 h-4" />
                <span className="text-xs font-black uppercase tracking-[0.12em]">{s.label}</span>
              </div>
            ))}
          </div>
          <div className="flex items-center gap-2 px-3 py-1 bg-white/60 rounded-full border-2 border-brand-dark/15 text-xs font-black uppercase tracking-[0.12em]">
            Step {step + 1} of 4: {['Design', 'Code', 'Gauntlet', 'Postmortem'][step]}
          </div>
        </div>

        <div className="p-8 md:p-12">
          {/* Step 0: Design Strategy */}
          {step === 0 && (
            <div className="space-y-8 animate-in fade-in duration-500">
              <div className="space-y-4">
                <h3 className="text-3xl font-black text-brand-dark uppercase tracking-tighter">
                  Architecture Design
                </h3>
                <div className="text-lg font-bold text-brand-dark/70 leading-relaxed max-w-2xl">
                  <RichText text={instruction} />
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <div className="space-y-6">
                  <div className="space-y-2">
                    <label
                      htmlFor="apply-strategy"
                      className="text-xs font-black uppercase tracking-widest text-brand-dark/40"
                    >
                      Model Strategy
                    </label>
                    <textarea
                      id="apply-strategy"
                      value={designDoc.strategy}
                      onChange={(e) => setDesignDoc({ ...designDoc, strategy: e.target.value })}
                      placeholder="Describe your algorithm, data structures, and edge-case handling..."
                      className="w-full p-4 h-32 bg-slate-50 border-3 border-brand-dark rounded-neo focus:outline-none focus:bg-white transition-colors font-bold text-sm"
                    />
                  </div>
                  <div className="space-y-2">
                    <label
                      htmlFor="apply-metric"
                      className="text-xs font-black uppercase tracking-widest text-brand-dark/40"
                    >
                      Evaluation Metric
                    </label>
                    <select
                      id="apply-metric"
                      value={designDoc.metric}
                      onChange={(e) => setDesignDoc({ ...designDoc, metric: e.target.value })}
                      className="w-full p-4 bg-slate-50 border-3 border-brand-dark rounded-neo font-black uppercase text-xs"
                    >
                      <option>Accuracy</option>
                      <option>Precision/Recall (F1)</option>
                      <option>Mean Squared Error</option>
                      <option>Log-Loss</option>
                    </select>
                  </div>
                </div>
                <div className="bg-[#FFC8DD] p-6 rounded-neo border-3 border-brand-dark shadow-[6px_6px_0px_0px_#330C2F] flex flex-col gap-4">
                  <div className="flex items-center gap-2">
                    <Lightbulb className="w-5 h-5 text-brand-dark" />
                    <span className="font-black uppercase text-xs tracking-widest">Architect Tip</span>
                  </div>
                  <p className="text-sm font-bold text-brand-dark/80 leading-relaxed italic">
                    &quot;A robust design starts with identifying edge cases and invariants before
                    writing code.&quot;
                  </p>
                </div>
              </div>

              <button
                onClick={startImplementation}
                disabled={designDoc.strategy.trim().length < 5 || savingDesign}
                className="w-full py-4 bg-brand-dark text-white border-3 border-brand-dark rounded-neo font-black uppercase text-sm tracking-widest shadow-[8px_8px_0px_0px_#CDB4DB] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all disabled:opacity-30 flex items-center justify-center gap-2"
              >
                {savingDesign && <Loader2 className="w-4 h-4 animate-spin" />}
                Start Implementation →
              </button>
            </div>
          )}

          {/* Step 1: Implementation */}
          {step === 1 && (
            <div className="animate-in fade-in duration-500 space-y-8">
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
                {/* Code Editor */}
                <div className="lg:col-span-2 space-y-4">
                  <div className="bg-brand-dark text-white p-3 rounded-t-neo border-x-3 border-t-3 border-brand-dark flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Code2 className="w-4 h-4 text-green-400" />
                      <span className="text-[10px] font-black uppercase tracking-widest">
                        pipeline.py
                      </span>
                    </div>
                    <button
                      onClick={handleRunCode}
                      disabled={runningCode}
                      className="flex items-center gap-2 px-4 py-1.5 bg-[#7B287D] hover:bg-[#923494] text-white rounded-neo-sm text-[10px] font-black uppercase tracking-widest disabled:opacity-50"
                    >
                      {runningCode ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Play className="w-3 h-3" />
                      )}
                      {runningCode ? 'Running...' : 'Run Code'}
                    </button>
                  </div>
                  <textarea
                    id="pipeline-code"
                    title="Python Pipeline Code"
                    value={code}
                    onChange={(e) => setCode(e.target.value)}
                    className="w-full h-[360px] p-6 bg-[#1E1E2F] text-[#D4D4D4] font-code text-sm border-3 border-brand-dark rounded-b-neo shadow-[8px_8px_0px_0px_#330C2F] focus:outline-none resize-none leading-relaxed"
                  />

                  {pyodideLoading && (
                    <div className="p-4 bg-blue-50 border-2 border-blue-400 rounded-neo flex items-center gap-3 text-xs font-bold text-blue-900">
                      <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                      <span>{pyodideLoadingMessage || 'Loading Python... first time takes ~10 s'}</span>
                    </div>
                  )}

                  {pyodideError && (
                    <div
                      role="alert"
                      className="p-4 bg-red-50 border-2 border-red-600 rounded-neo text-xs font-bold text-red-900"
                    >
                      {pyodideError}
                    </div>
                  )}

                  {codeOutput && (
                    <div className="w-full bg-[#0F0F17] border-3 border-brand-dark rounded-neo p-5 font-code text-xs shadow-[6px_6px_0px_0px_#330C2F]">
                      <div className="flex items-center gap-2 mb-2 text-white/40 uppercase font-black tracking-widest">
                        <Terminal className="w-3.5 h-3.5" /> Python Output
                      </div>
                      {codeOutput.stdout && (
                        <pre className="text-green-400 whitespace-pre-wrap">{codeOutput.stdout}</pre>
                      )}
                      {codeOutput.stderr && (
                        <pre className="text-red-400 whitespace-pre-wrap">{codeOutput.stderr}</pre>
                      )}
                      {!codeOutput.stdout && !codeOutput.stderr && (
                        <p className="text-white/50">Executed with no output or errors.</p>
                      )}
                    </div>
                  )}
                </div>

                {/* Milestones Sidebar */}
                <div className="space-y-4">
                  <h4 className="text-[10px] font-black uppercase tracking-widest text-brand-dark/40 flex items-center gap-2">
                    <Zap className="w-4 h-4" /> Pipeline Checkpoints
                  </h4>
                  <div className="space-y-3">
                    {milestones.map((m) => (
                      <div
                        key={m.id}
                        className={cn(
                          'p-4 border-2 rounded-neo transition-all flex items-center justify-between',
                          m.status === 'passed'
                            ? 'bg-green-50 border-green-600 shadow-[4px_4px_0px_0px_#166534]'
                            : m.status === 'failed'
                              ? 'bg-red-50 border-red-600'
                              : 'bg-white border-brand-dark/10'
                        )}
                      >
                        <div>
                          <div className="font-black text-xs uppercase tracking-tight">
                            <RichText text={m.title} />
                          </div>
                          <div className="text-[10px] font-bold text-brand-dark/50">
                            <RichText text={m.description} />
                          </div>
                        </div>
                        {m.status === 'passed' && (
                          <CheckCircle2 className="w-5 h-5 text-green-600 shrink-0" />
                        )}
                        {m.status === 'failed' && (
                          <XCircle className="w-5 h-5 text-red-600 shrink-0" />
                        )}
                      </div>
                    ))}
                  </div>

                  <button
                    onClick={() => {
                      setGauntletStatus('idle');
                      setStep(2);
                    }}
                    className="w-full bg-[#CDB4DB] text-brand-dark border-3 border-brand-dark p-4 rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center justify-center gap-2 mt-4"
                  >
                    Proceed to Gauntlet <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Step 2: The Gauntlet */}
          {step === 2 && (
            <div className="animate-in zoom-in-95 duration-500 flex flex-col items-center gap-8 py-4">
              <div className="text-center space-y-2">
                <h3 className="text-4xl font-black text-brand-dark uppercase tracking-tighter">
                  The Gauntlet
                </h3>
                <p className="text-brand-dark/50 font-bold uppercase tracking-widest text-xs">
                  Automated Pyodide Milestone Verification
                </p>
              </div>

              <div className="w-full max-w-2xl bg-[#1A1A1A] border-4 border-brand-dark rounded-neo shadow-[12px_12px_0px_0px_#330C2F] p-8 space-y-6">
                {gauntletStatus === 'idle' && (
                  <div className="flex flex-col items-center gap-6 py-6 text-center">
                    <div className="w-20 h-20 rounded-full border-4 border-red-500/30 flex items-center justify-center">
                      <ShieldAlert className="w-10 h-10 text-red-500" />
                    </div>
                    <p className="text-white font-mono text-sm max-w-md">
                      Execute every milestone assertion against your implementation in Python.
                    </p>
                    <div className="flex gap-4">
                      <button
                        onClick={() => setStep(1)}
                        className="bg-white text-brand-dark border-3 border-brand-dark px-6 py-3 rounded-neo font-black uppercase text-xs tracking-widest flex items-center gap-2"
                      >
                        <ArrowLeft className="w-4 h-4" /> Edit Code
                      </button>
                      <button
                        onClick={runGauntlet}
                        className="bg-red-500 text-white border-3 border-brand-dark px-8 py-3 rounded-neo font-black uppercase text-xs tracking-[0.2em] shadow-[6px_6px_0px_0px_#330C2F]"
                      >
                        Run Gauntlet Tests
                      </button>
                    </div>
                  </div>
                )}

                {gauntletStatus !== 'idle' && (
                  <div className="space-y-6">
                    <div className="flex justify-between items-center text-xs font-mono">
                      <span className="text-green-400">
                        {gauntletStatus === 'running'
                          ? 'RUNNING_MILESTONE_TESTS...'
                          : `ROBUSTNESS: ${passedCount} / ${totalCount} (${robustnessPercent}%)`}
                      </span>
                      {gauntletStatus === 'running' && (
                        <Loader2 className="w-4 h-4 animate-spin text-green-400" />
                      )}
                    </div>

                    <div className="space-y-3">
                      {milestones.map((m) => (
                        <div
                          key={m.id}
                          className="p-4 rounded border border-white/10 bg-white/5 space-y-2"
                        >
                          <div className="flex items-center justify-between text-sm font-mono text-white">
                            <span>{m.title}</span>
                            <span
                              className={cn(
                                'text-xs font-black uppercase',
                                m.status === 'passed'
                                  ? 'text-green-400'
                                  : m.status === 'failed'
                                    ? 'text-red-400'
                                    : 'text-yellow-400'
                              )}
                            >
                              {m.status === 'passed'
                                ? 'PASSED'
                                : m.status === 'failed'
                                  ? 'FAILED'
                                  : 'RUNNING'}
                            </span>
                          </div>
                          {m.error && (
                            <pre className="text-xs text-red-300 whitespace-pre-wrap font-mono">
                              {m.error}
                            </pre>
                          )}
                        </div>
                      ))}
                    </div>

                    {gauntletStatus === 'completed' && (
                      <div className="flex justify-between items-center pt-4 border-t border-white/10">
                        <button
                          onClick={() => setStep(1)}
                          className="bg-white text-brand-dark border-3 border-brand-dark px-6 py-3 rounded-neo font-black uppercase text-xs tracking-widest flex items-center gap-2"
                        >
                          <ArrowLeft className="w-4 h-4" /> Back to Code
                        </button>
                        <button
                          onClick={() => setStep(3)}
                          disabled={!allMilestonesPassed}
                          className="bg-[#7B287D] text-white border-3 border-brand-dark px-8 py-3 rounded-neo font-black uppercase text-xs tracking-widest disabled:opacity-40 flex items-center gap-2"
                        >
                          Continue to Postmortem <ArrowRight className="w-4 h-4" />
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Step 3: Reflection / Postmortem */}
          {step === 3 && (
            <div className="space-y-8 animate-in fade-in slide-in-from-right-8 duration-500 max-w-2xl mx-auto">
              <div className="bg-[#E0FAFF] p-8 rounded-neo border-3 border-brand-dark shadow-[10px_10px_0px_0px_#A7C7E7]">
                <div className="flex items-center gap-3 mb-6">
                  <div className="p-2 bg-[#A7C7E7] rounded-lg border-2 border-brand-dark shadow-[2px_2px_0px_0px_#330C2F]">
                    <Target className="w-6 h-6 text-brand-dark" />
                  </div>
                  <div>
                    <h3 className="font-heading font-black text-2xl uppercase tracking-tighter leading-none">
                      Final Postmortem
                    </h3>
                    <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/40">
                      Reflection Phase
                    </span>
                  </div>
                </div>

                <div className="space-y-4">
                  <p className="text-sm font-bold text-brand-dark/70 leading-relaxed">
                    Your solution passed{' '}
                    <span className="text-brand-dark font-black underline decoration-[#7B287D] decoration-4">
                      {passedCount} / {totalCount}
                    </span>{' '}
                    milestones ({robustnessPercent}%).
                    <span className="block mt-3 italic font-black text-brand-dark">
                      What edge cases did you handle, and what would you improve for production?
                    </span>
                  </p>

                  <textarea
                    id="apply-reflection"
                    value={reflection}
                    onChange={(e) => setReflection(e.target.value)}
                    placeholder="Write at least 50 characters reflecting on your implementation and edge cases..."
                    className="w-full p-6 h-40 bg-white border-3 border-brand-dark rounded-neo-sm font-bold text-sm outline-none focus:translate-x-1 focus:translate-y-1 focus:shadow-none shadow-[4px_4px_0px_0px_#330C2F] transition-all placeholder:text-brand-dark/20"
                  />
                  <p className="text-[11px] font-black uppercase tracking-widest text-brand-dark/50">
                    {reflection.trim().length} / {MIN_REFLECTION_CHARS} minimum characters
                  </p>
                </div>
              </div>

              {submitError && (
                <div className="p-4 bg-red-50 border-3 border-red-600 rounded-neo text-xs font-bold text-red-900">
                  {submitError}
                </div>
              )}

              <button
                onClick={handleFinalizeApply}
                disabled={reflection.trim().length < MIN_REFLECTION_CHARS || submitting}
                className="w-full py-6 bg-brand-dark text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-sm tracking-[0.2em] shadow-[8px_8px_0px_0px_#CDB4DB] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all disabled:opacity-30 flex items-center justify-center gap-3"
              >
                {submitting && <Loader2 className="w-5 h-5 animate-spin" />}
                Seal Solution &amp; Complete Chapter <ArrowRight className="w-5 h-5" />
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
