'use client';

import React, { useState } from 'react';
import { 
  Rocket, CheckCircle2, Loader2, FlaskConical, 
  FileText, Code2, ShieldAlert, Cpu, Timer, BarChart, 
  Terminal, ArrowRight, Zap, Target, Bug, Lightbulb, MonitorPlay
} from 'lucide-react';
import { cn } from '@/lib/utils';

interface Milestone {
  id: string;
  title: string;
  description: string;
  status: 'pending' | 'loading' | 'completed';
}

interface ApplyCellProps {
  topicId?: string;
  instruction?: string;
  onComplete?: () => void;
  milestones?: any[];
}

export default function ApplyCell({ 
  topicId,
  instruction = "Apply your knowledge to solve a real-world problem.",
  onComplete,
  milestones: providedMilestones
}: ApplyCellProps) {
  const [step, setStep] = useState<0 | 1 | 2 | 3>(0); // 0: Design, 1: Implementation, 2: Gauntlet, 3: Reflection
  const [designDoc, setDesignDoc] = useState({
    strategy: '',
    metric: 'Accuracy',
    cleaning: ''
  });
  const [code, setCode] = useState(`# Implement your solution here\nimport numpy as np\n\ndef solve():\n    pass`);
  const [reflection, setReflection] = useState('');
  
  const [loading, setLoading] = useState(false);
  const [milestones, setMilestones] = useState<Milestone[]>(() => {
    if (providedMilestones && providedMilestones.length > 0) {
      return providedMilestones.map(m => ({
        ...m,
        status: 'pending'
      }));
    }
    return [];
  });

  const [gauntletStatus, setGauntletStatus] = useState<'idle' | 'running' | 'completed'>('idle');
  const [robustnessScore, setRobustnessScore] = useState<number | null>(null);

  const startImplementation = () => {
    if (designDoc.strategy.length < 5) return;
    setStep(1);
  };

  const runPipeline = async () => {
    setLoading(true);
    // Simulate pipeline steps
    if (milestones.length > 0) {
      for (let i = 0; i < milestones.length; i++) {
        setMilestones(prev => prev.map((m, idx) => idx === i ? { ...m, status: 'loading' } : m));
        await new Promise(r => setTimeout(r, 800));
        setMilestones(prev => prev.map((m, idx) => idx === i ? { ...m, status: 'completed' } : m));
      }
    } else {
      await new Promise(r => setTimeout(r, 1500));
    }
    setLoading(false);
    setStep(2);
  };

  const startGauntlet = async () => {
    setGauntletStatus('running');
    await new Promise(r => setTimeout(r, 3000));
    const score = Math.floor(Math.random() * 20 + 75);
    setRobustnessScore(score);
    setGauntletStatus('completed');
    setTimeout(() => setStep(3), 2500); // Transition to Reflection
  };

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
              { id: 3, label: 'Postmortem', icon: Target }
            ].map((s) => (
              <div key={s.id} className={cn(
                "flex items-center gap-2 transition-all",
                step === s.id ? "opacity-100 scale-110" : "opacity-30"
              )}>
                <s.icon className="w-4 h-4" />
                <span className="text-[10px] font-black uppercase tracking-widest">{s.label}</span>
              </div>
            ))}
          </div>
          <div className="flex items-center gap-2 px-3 py-1 bg-white/50 rounded-full border-2 border-brand-dark/10 text-[9px] font-black uppercase tracking-widest">
            Phase 0{step + 1}
          </div>
        </div>

        <div className="p-8 md:p-12">
          {/* Step 0: Design Strategy */}
          {step === 0 && (
            <div className="space-y-8 animate-in fade-in duration-500">
              <div className="space-y-4">
                <h3 className="text-3xl font-black text-brand-dark uppercase tracking-tighter">Architecture Design</h3>
                <p className="text-lg font-bold text-brand-dark/70 leading-relaxed max-w-2xl">{instruction}</p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <div className="space-y-6">
                  <div className="space-y-2">
                    <label className="text-xs font-black uppercase tracking-widest text-brand-dark/40">Model Strategy</label>
                    <textarea 
                      value={designDoc.strategy}
                      onChange={(e) => setDesignDoc({...designDoc, strategy: e.target.value})}
                      placeholder="e.g. Using a Gradient Boosted Tree with early stopping..."
                      className="w-full p-4 h-32 bg-slate-50 border-3 border-brand-dark rounded-neo focus:outline-none focus:bg-white transition-colors font-bold text-sm"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-xs font-black uppercase tracking-widest text-brand-dark/40">Evaluation Metric</label>
                    <select 
                      value={designDoc.metric}
                      onChange={(e) => setDesignDoc({...designDoc, metric: e.target.value})}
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
                     &quot;A robust design starts with choosing the right metric for your data distribution. Think about class imbalance.&quot;
                   </p>
                </div>
              </div>

              <button 
                onClick={startImplementation}
                disabled={designDoc.strategy.length < 5}
                className="w-full py-4 bg-brand-dark text-white border-3 border-brand-dark rounded-neo font-black uppercase text-sm tracking-widest shadow-[8px_8px_0px_0px_#CDB4DB] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all disabled:opacity-30"
              >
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
                      <span className="text-[10px] font-black uppercase tracking-widest">pipeline.py</span>
                    </div>
                    <div className="flex gap-2">
                      <div className="w-2 h-2 rounded-full bg-red-400" />
                      <div className="w-2 h-2 rounded-full bg-yellow-400" />
                      <div className="w-2 h-2 rounded-full bg-green-400" />
                    </div>
                  </div>
                  <textarea 
                    id="pipeline-code"
                    title="Python Pipeline Code"
                    value={code}
                    onChange={(e) => setCode(e.target.value)}
                    className="w-full h-[400px] p-6 bg-[#1E1E2F] text-[#D4D4D4] font-code text-sm border-3 border-brand-dark rounded-b-neo shadow-[8px_8px_0px_0px_#330C2F] focus:outline-none resize-none leading-relaxed"
                  />
                </div>

                {/* Milestones Sidebar */}
                <div className="space-y-4">
                  <h4 className="text-[10px] font-black uppercase tracking-widest text-brand-dark/40 flex items-center gap-2">
                    <Zap className="w-4 h-4" /> Pipeline Checkpoints
                  </h4>
                  <div className="space-y-3">
                    {milestones.map((m) => (
                      <div key={m.id} className={cn(
                        "p-4 border-2 rounded-neo transition-all flex items-center justify-between",
                        m.status === 'completed' ? "bg-green-50 border-green-600 shadow-[4px_4px_0px_0px_#166534]" : 
                        m.status === 'loading' ? "bg-blue-50 border-blue-600 animate-pulse" :
                        "bg-white border-brand-dark/10"
                      )}>
                        <div>
                          <p className="font-black text-xs uppercase tracking-tight">{m.title}</p>
                          <p className="text-[10px] font-bold text-brand-dark/50">{m.description}</p>
                        </div>
                        {m.status === 'completed' && <CheckCircle2 className="w-5 h-5 text-green-600" />}
                        {m.status === 'loading' && <Loader2 className="w-5 h-5 animate-spin text-blue-600" />}
                      </div>
                    ))}
                  </div>
                  
                  <button 
                    onClick={runPipeline}
                    disabled={loading}
                    className="w-full bg-[#CDB4DB] text-brand-dark border-3 border-brand-dark p-4 rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all flex items-center justify-center gap-2 mt-4"
                  >
                    {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Rocket className="w-4 h-4" />}
                    Execute Pipeline
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Step 2: The Gauntlet */}
          {step === 2 && (
            <div className="animate-in zoom-in-95 duration-500 flex flex-col items-center gap-8 py-8">
              <div className="text-center space-y-2">
                <h3 className="text-4xl font-black text-brand-dark uppercase tracking-tighter">The Gauntlet</h3>
                <p className="text-brand-dark/50 font-bold uppercase tracking-widest text-xs">Adversarial Robustness Testing</p>
              </div>

              <div className="relative w-full max-w-2xl aspect-video bg-[#1A1A1A] border-4 border-brand-dark rounded-neo shadow-[12px_12px_0px_0px_#330C2F] overflow-hidden group">
                <div className="absolute inset-0 opacity-10 pointer-events-none bg-[radial-gradient(#33FF33_1px,transparent_1px)] [background-size:20px_20px]" />
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-6 p-8">
                  {gauntletStatus === 'idle' && (
                    <>
                      <div className="w-20 h-20 rounded-full border-4 border-red-500/30 flex items-center justify-center animate-pulse">
                        <ShieldAlert className="w-10 h-10 text-red-500" />
                      </div>
                      <p className="text-white font-mono text-center max-w-sm">Ready to attack your model with noisy, missing, and non-IID data samples.</p>
                      <button 
                        onClick={startGauntlet}
                        className="bg-red-500 text-white border-3 border-brand-dark px-10 py-4 rounded-neo font-black uppercase text-sm tracking-[0.2em] shadow-[6px_6px_0px_0px_#330C2F]"
                      >
                        Start Challenge
                      </button>
                    </>
                  )}

                  {gauntletStatus === 'running' && (
                    <div className="w-full space-y-6">
                      <div className="flex justify-between text-green-400 font-mono text-xs">
                        <span>ATTACKING_SYSTEM_INTEGRITY...</span>
                        <span className="animate-pulse">RUNNING</span>
                      </div>
                      <div className="space-y-4">
                        {['Injecting NaN values', 'Synthesizing Outliers', 'Shifting Feature Distribution'].map((t, i) => (
                          <div key={i} className={cn(
                            "flex items-center gap-3 text-white font-mono text-sm animate-in slide-in-from-left duration-500",
                            i === 1 ? "delay-[1000ms]" : i === 2 ? "delay-[2000ms]" : ""
                          )}>
                            <Bug className="w-4 h-4 text-red-500" />
                            <span>{t}</span>
                            <div className="flex-1 border-b border-dashed border-white/20" />
                            <span className="text-green-500">DEFLECTED</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {gauntletStatus === 'completed' && (
                    <div className="flex flex-col items-center gap-6 animate-in zoom-in-95">
                      <div className="relative">
                        <div className="w-32 h-32 rounded-full border-8 border-green-500 flex items-center justify-center">
                          <span className="text-4xl font-black text-green-500">{robustnessScore}%</span>
                        </div>
                        <div className="absolute -top-2 -right-2 bg-brand-dark p-2 rounded-full border-2 border-white">
                          <CheckCircle2 className="w-6 h-6 text-green-500" />
                        </div>
                      </div>
                      <div className="text-center">
                        <h4 className="text-white text-2xl font-black uppercase tracking-tight">Robustness Verified</h4>
                        <p className="text-white/60 font-mono text-xs mt-1">Model exceeded production stability thresholds.</p>
                      </div>
                      <div className="text-white/40 text-[9px] uppercase font-black tracking-widest animate-pulse">
                        Transitioning to Postmortem...
                      </div>
                    </div>
                  )}
                </div>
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
                     <h3 className="font-heading font-black text-2xl uppercase tracking-tighter leading-none">Final Postmortem</h3>
                     <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/40">Reflection Phase</span>
                   </div>
                 </div>
                 
                 <div className="space-y-6">
                    <p className="text-sm font-bold text-brand-dark/70 leading-relaxed">
                      Your solution achieved a robustness score of <span className="text-brand-dark font-black underline decoration-[#7B287D] decoration-4">{robustnessScore}%</span>. 
                      In a production environment, system failures are often silent. 
                      <span className="block mt-4 italic font-black text-brand-dark">What is the single biggest improvement you would make to ensure this model stays robust over time?</span>
                    </p>
                    
                    <textarea 
                        value={reflection}
                        onChange={(e) => setReflection(e.target.value)}
                        placeholder="e.g. Implement data drift monitoring, automated retraining loops, or more aggressive feature engineering..."
                        className="w-full p-6 h-40 bg-white border-3 border-brand-dark rounded-neo-sm font-bold text-sm outline-none focus:translate-x-1 focus:translate-y-1 focus:shadow-none shadow-[4px_4px_0px_0px_#330C2F] transition-all placeholder:text-brand-dark/20"
                    />
                 </div>
               </div>
               
               <button 
                 onClick={onComplete}
                 disabled={reflection.length < 15}
                 className="w-full py-6 bg-brand-dark text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-sm tracking-[0.2em] shadow-[8px_8px_0px_0px_#CDB4DB] hover:translate-x-1 hover:translate-y-1 hover:shadow-none transition-all disabled:opacity-30 flex items-center justify-center gap-3"
               >
                 Seal Solution & Archive <ArrowRight className="w-5 h-5" />
               </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
