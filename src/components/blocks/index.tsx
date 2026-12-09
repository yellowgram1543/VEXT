'use client';

import React, { useState } from 'react';
import { cn } from '@/lib/utils';
import { 
  BrainCircuit, Lightbulb, AlertTriangle, HelpCircle, 
  BookOpen, ChevronRight, MessageSquare, Globe, Zap, Target
} from 'lucide-react';
import { PortableText } from '@portabletext/react';
import RichText from '../RichText';
import Visualizer from '../visualizers';
import type { BlockType } from '@/content/registry-keys';

/**
 * THE BLOCK REGISTRY
 * Implementation of the "Modular Teaching Toolkit"
 */

interface BlockProps {
  id?: string;
  title?: string;
  content?: any;
  data?: any;
  meta?: any;
  steps?: any[];
  type?: string;
  anchor?: string;
  misconception?: string;
  correction?: string;
  question?: any;
  hint?: string;
  insight?: string;
  formula?: string;
  explanation?: string;
  answer?: string;
  counter?: string;
  items?: any[][];
  headers?: string[];
  intuition?: string;
  itemA?: any;
  itemB?: any;
}

const MentalModelBlock = ({ anchor, content }: BlockProps) => (
  <div className="bg-[#330C2F] text-white p-6 rounded-neo shadow-[6px_6px_0px_0px_#7B287D] transform rotate-[-0.5deg] my-8 border-t-4 border-brand-primary">
    <div className="flex items-center gap-3 mb-4">
      <BrainCircuit className="w-6 h-6 text-brand-primary animate-pulse" />
      <span className="text-[10px] font-black uppercase tracking-[0.2em] text-brand-primary/60">Mental Model Anchor</span>
    </div>
    <h3 className="text-xl font-black mb-3 italic tracking-tight">&quot;<RichText text={anchor || ''} />&quot;</h3>
    <div className="text-xs font-medium text-white/70 leading-relaxed">
      <RichText text={content || ''} />
    </div>
  </div>
);

const PitfallBlock = ({ misconception, correction }: BlockProps) => (
  <div className="bg-orange-50 border-3 border-orange-200 p-6 rounded-neo my-8 relative overflow-hidden">
    <div className="absolute top-0 right-0 p-4 opacity-10">
      <AlertTriangle className="w-12 h-12 text-orange-500" />
    </div>
    <div className="space-y-4 relative z-10">
      <div className="space-y-1">
        <span className="text-[8px] font-black uppercase text-orange-600 tracking-widest">Common Pitfall</span>
        <div className="text-sm font-bold text-orange-900 line-through decoration-2 opacity-60">
          <RichText text={misconception || ''} />
        </div>
      </div>
      <div className="flex items-start gap-3 bg-white p-3 rounded-neo-sm border-2 border-orange-100 shadow-sm">
        <ChevronRight className="w-4 h-4 text-orange-500 mt-1 shrink-0" />
        <div>
          <span className="text-[8px] font-black uppercase text-green-600 tracking-widest">The Correction</span>
          <div className="text-sm font-black text-brand-dark">
            <RichText text={correction || ''} />
          </div>
        </div>
      </div>
    </div>
  </div>
);

const AnalogyBlock = ({ title, content }: BlockProps) => (
  <div className="bg-[#F1D6FF] border-3 border-brand-dark p-6 rounded-neo my-8 shadow-[6px_6px_0px_0px_#330C2F]">
    <div className="flex items-center gap-3 mb-3">
      <Lightbulb className="w-5 h-5 text-[#7B287D]" />
      <h4 className="text-[10px] font-black uppercase tracking-widest text-[#7B287D]">
        <RichText text={title || 'The Analogy'} />
      </h4>
    </div>
    <div className="text-base font-bold text-brand-dark/80 italic leading-relaxed pl-8 border-l-3 border-[#7B287D]/20">
      <RichText text={content || ''} />
    </div>
  </div>
);

const SocraticBlock = ({ question, hint }: BlockProps) => (
  <div className="bg-white border-3 border-dashed border-brand-dark/20 p-6 rounded-neo my-8 hover:border-[#7B287D]/40 transition-colors group">
    <div className="flex items-start gap-4">
      <div className="p-2 bg-slate-50 rounded-lg border-2 border-brand-dark/5 group-hover:bg-[#F1D6FF]/30 transition-colors">
        <HelpCircle className="w-5 h-5 text-brand-dark/40 group-hover:text-[#7B287D]" />
      </div>
      <div className="space-y-3">
        <div className="text-sm font-black text-brand-dark leading-snug"><RichText text={question || ''} /></div>
        {hint && (
          <details className="cursor-pointer">
            <summary className="text-[9px] font-black uppercase tracking-widest text-brand-dark/30 hover:text-[#7B287D] transition-colors">
              Need a nudge?
            </summary>
            <div className="mt-2 text-[11px] font-bold text-[#7B287D] italic bg-[#F1D6FF]/20 p-2 rounded border border-[#7B287D]/10">
              <RichText text={hint || ''} />
            </div>
          </details>
        )}
      </div>
    </div>
  </div>
);

const WorkedExampleBlock = ({ title, steps, insight }: BlockProps) => (
  <div className="bg-white border-3 border-brand-dark rounded-neo my-8 overflow-hidden shadow-[8px_8px_0px_0px_#330C2F]">
    <div className="bg-[#A7C7E7] px-6 py-3 border-b-3 border-brand-dark flex justify-between items-center">
      <div className="flex items-center gap-2">
        <BookOpen className="w-4 h-4 text-brand-dark" />
        <span className="text-[10px] font-black uppercase tracking-widest">
          <RichText text={title || 'Worked Example'} />
        </span>
      </div>
    </div>
    <div className="p-6 space-y-6">
      {steps?.map((step: any, i: number) => (
        <div key={i} className="flex gap-4 group">
          <div className="flex flex-col items-center">
            <div className="w-6 h-6 rounded-full border-2 border-brand-dark flex items-center justify-center text-[10px] font-black group-hover:bg-[#A7C7E7] transition-colors">
              {i + 1}
            </div>
            {i < steps.length - 1 && <div className="w-0.5 flex-1 bg-brand-dark/10 my-1" />}
          </div>
          <div className="pb-4">
             <h5 className="text-[10px] font-black uppercase tracking-widest text-brand-dark/30 mb-1">
               <RichText text={step.label || ''} />
             </h5>
             <div className="text-sm font-bold text-brand-dark/80">
               <RichText text={step.content || ''} />
             </div>
          </div>
        </div>
      ))}
      {insight && (
        <div className="mt-4 pt-4 border-t-2 border-dashed border-brand-dark/10 flex items-start gap-3">
          <MessageSquare className="w-4 h-4 text-[#7B287D] shrink-0 mt-0.5" />
          <div className="text-[11px] font-black text-[#7B287D]/80 tracking-tight">
            <RichText text={insight} />
          </div>
        </div>
      )}
    </div>
  </div>
);

const StoryBlock = ({ title, content, type }: BlockProps) => (
  <div className={cn(
    "p-8 rounded-neo my-8 border-3 border-brand-dark shadow-[6px_6px_0px_0px_#330C2F]",
    type === 'case-study' ? "bg-emerald-50" : "bg-amber-50"
  )}>
    <div className="flex items-center gap-3 mb-4">
      <div className={cn(
        "p-2 rounded-lg border-2 border-brand-dark shadow-[2px_2px_0px_0px_#330C2F]",
        type === 'case-study' ? "bg-emerald-200" : "bg-amber-200"
      )}>
        <Globe className="w-4 h-4 text-brand-dark" />
      </div>
      <span className="text-[10px] font-black uppercase tracking-widest text-brand-dark/60">
        {type === 'case-study' ? 'Real-World Case Study' : 'Historical Context'}
      </span>
    </div>
    <h3 className="text-xl font-black mb-4 tracking-tight">
      <RichText text={title || ''} />
    </h3>
    <div className="text-sm font-bold text-brand-dark/80 leading-relaxed">
      <RichText text={content || ''} />
    </div>
  </div>
);

const ThinkAloudBlock = ({ content }: BlockProps) => (
  <div className="flex gap-4 my-8 items-start px-4">
    <div className="w-12 h-12 rounded-full border-3 border-brand-dark bg-brand-primary overflow-hidden shrink-0 shadow-[3px_3px_0px_0px_#330C2F]">
       <div className="w-full h-full bg-[#7B287D] flex items-center justify-center text-white font-black text-xs">AI</div>
    </div>
    <div className="relative bg-white border-3 border-brand-dark p-4 rounded-neo-sm shadow-[4px_4px_0px_0px_#330C2F]">
      <div className="absolute top-4 -left-3 w-4 h-4 bg-white border-l-3 border-b-3 border-brand-dark transform rotate-45" />
      <span className="text-[8px] font-black uppercase text-[#7B287D] tracking-widest block mb-1">Expert Thought Loop</span>
      <div className="text-xs font-bold text-brand-dark/70 leading-relaxed">
        <RichText text={content || ''} />
      </div>
    </div>
  </div>
);

const CounterExampleBlock = ({ misconception, correction, title, content }: BlockProps) => (
  <div className="bg-slate-900 text-white p-6 rounded-neo my-8 border-t-8 border-red-500 shadow-[8px_8px_0px_0px_#330C2F]">
    <div className="flex items-center gap-2 mb-4 text-red-400">
      <AlertTriangle className="w-5 h-5" />
      <span className="text-[10px] font-black uppercase tracking-widest">The Counter-Intuition</span>
    </div>
    <div className="space-y-4">
      {(misconception || title) && (
        <div className="opacity-50 line-through text-sm italic">
          <RichText text={misconception || title || ''} />
        </div>
      )}
      <div className="text-base font-black text-white bg-white/10 p-4 rounded border-l-4 border-green-400">
        &quot;<RichText text={correction || content || ''} />&quot;
      </div>
    </div>
  </div>
);

const FormulaIntuitionBlock = ({ formula, explanation, intuition }: BlockProps) => (
  <div className="my-8 space-y-4">
    <div className="bg-slate-50 border-3 border-brand-dark p-8 rounded-neo text-center">
      <div className="text-2xl mb-4"><RichText text={formula || ''} block /></div>
      <div className="h-[1px] w-12 bg-brand-dark/10 mx-auto mb-4" />
      <div className="text-xs font-black uppercase tracking-widest text-brand-dark/40">
        <RichText text={explanation || ''} />
      </div>
    </div>
    <div className="bg-[#E0FAFF] p-4 rounded-neo-sm border-2 border-[#A7C7E7] flex items-start gap-3">
      <Zap className="w-4 h-4 text-[#0077B6] shrink-0 mt-0.5" />
      <div className="text-[11px] font-bold text-[#0077B6] leading-relaxed">
        <span className="font-black uppercase text-[10px] tracking-widest mr-2">Intuition:</span>
        <RichText text={intuition || ''} />
      </div>
    </div>
  </div>
);

const PredictionBlock = ({ question, answer, explanation }: BlockProps) => {
  const [isRevealed, setIsRevealed] = useState(false);
  const [prediction, setPrediction] = useState('');

  return (
    <div className="bg-white border-3 border-brand-dark rounded-neo my-8 overflow-hidden shadow-[8px_8px_0px_0px_#330C2F]">
      <div className="bg-[#FFADAD] px-6 py-3 border-b-3 border-brand-dark flex items-center gap-2">
        <Target className="w-4 h-4 text-brand-dark" />
        <span className="text-[10px] font-black uppercase tracking-widest">Mental Prediction Task</span>
      </div>
      <div className="p-6 space-y-6">
        <div className="text-base font-black text-brand-dark">
          <RichText text={question || ''} />
        </div>
        
        {!isRevealed ? (
          <div className="space-y-4">
            <textarea 
              value={prediction}
              onChange={(e) => setPrediction(e.target.value)}
              placeholder="Type your prediction here first..."
              className="w-full p-4 h-24 bg-slate-50 border-2 border-brand-dark/10 rounded-neo-sm font-bold text-sm outline-none focus:border-[#7B287D] transition-colors"
            />
            <button 
              onClick={() => setIsRevealed(true)}
              disabled={prediction.length < 3}
              className="w-full py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all disabled:opacity-30"
            >
              Commit & Reveal Reality
            </button>
          </div>
        ) : (
          <div className="animate-in zoom-in-95 duration-300 space-y-4">
            <div className="p-4 bg-green-50 border-2 border-green-200 rounded-neo-sm">
              <span className="text-[8px] font-black uppercase text-green-600 tracking-widest block mb-1">The Reality</span>
              <div className="text-sm font-black text-brand-dark"><RichText text={answer || ''} /></div>
            </div>
            <div className="p-4 bg-slate-50 border-2 border-brand-dark/5 rounded-neo-sm">
              <span className="text-[8px] font-black uppercase text-brand-dark/40 tracking-widest block mb-1">Expert Reasoning</span>
              <div className="text-xs font-bold text-brand-dark/70 leading-relaxed">
                <RichText text={explanation || ''} />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

const ComparisonBlock = ({ items, headers }: BlockProps) => (
  <div className="my-8 overflow-hidden border-3 border-brand-dark rounded-neo shadow-[8px_8px_0px_0px_#330C2F]">
    <table className="w-full text-left border-collapse bg-white">
      <thead>
        <tr className="bg-slate-100 border-b-3 border-brand-dark">
          {headers?.map((h: string, i: number) => (
            <th key={i} className="p-4 text-[10px] font-black uppercase tracking-widest text-brand-dark/60">
              <RichText text={h} />
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {items?.map((row: any[], i: number) => (
          <tr key={i} className="border-b-2 border-brand-dark/5 last:border-0 hover:bg-slate-50/50 transition-colors">
            {row.map((cell: any, j: number) => (
              <td key={j} className="p-4 text-xs font-bold text-brand-dark/80">
                {typeof cell === 'string' ? <RichText text={cell} /> : cell}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

const TextBlock = ({ content }: BlockProps) => {
  if (typeof content === 'string') {
    return (
      <div className="my-6 text-sm md:text-base font-body font-medium text-brand-dark/85 leading-relaxed">
        <RichText text={content} />
      </div>
    );
  }
  if (Array.isArray(content)) {
    return (
      <div className="prose prose-slate max-w-none prose-sm font-body font-bold text-brand-dark/70 leading-relaxed my-4">
        <PortableText value={content} />
      </div>
    );
  }
  return null;
};

export const BlockRegistry: Record<BlockType, React.FC<BlockProps>> = {
  'text': ({ content }) => <TextBlock content={content} />,
  'mental-model': ({ meta, content }) => <MentalModelBlock anchor={meta?.anchor} content={content} />,
  'pitfall': ({ meta }) => <PitfallBlock misconception={meta?.misconception} correction={meta?.correction} />,
  'analogy': ({ title, content }) => <AnalogyBlock title={title} content={content} />,
  'socratic-prompt': ({ content, meta }) => <SocraticBlock question={content} hint={meta?.insight} />,
  'worked-example': ({ title, data, meta }) => <WorkedExampleBlock title={title} steps={data} insight={meta?.insight} />,
  'visualizer': ({ data, meta, title }) => <Visualizer name={data?.lens} data={data?.visualizerData || data} title={title || meta?.anchor} />,
  'story': ({ title, content }) => <StoryBlock title={title} content={content} type="story" />,
  'case-study': ({ title, content }) => <StoryBlock title={title} content={content} type="case-study" />,
  'think-aloud': ({ content }) => <ThinkAloudBlock content={content} />,
  'counterexample': ({ meta, title, content }) => <CounterExampleBlock misconception={meta?.misconception} correction={meta?.correction} title={title} content={content} />,
  'formula-intuition': ({ data, content, meta }) => <FormulaIntuitionBlock formula={data?.formula} explanation={content} intuition={meta?.insight} />,
  'prediction-prompt': ({ content, data }) => <PredictionBlock question={content} answer={data?.answer} explanation={data?.explanation} />,
  'comparison': ({ data }) => <ComparisonBlock items={data?.items} headers={data?.headers} />,
  'comparator': ({ data }) => <Visualizer name="comparator" data={data?.visualizerData || data} />,
  'pipeline': ({ data, title }) => <Visualizer name="pipeline" data={data?.visualizerData || data} title={title} />,
  'concept-map': ({ data, title }) => <Visualizer name={data?.lens || 'pipeline'} data={data?.visualizerData || data} title={title || 'Structural Logic: Concept Map'} />,
  'diagram': ({ data, title }) => <Visualizer name={data?.lens || 'graph'} data={data?.visualizerData || data} title={title || 'Visual Schematic'} />,
  'simulation': ({ data, title }) => <Visualizer name="simulator" data={data?.visualizerData || data} title={title || 'Dynamic Simulation'} />,
};

export default function TeachingBlock({ block }: { block: BlockProps }) {
  console.log('Rendering TeachingBlock:', block.type, block);
  const Component = BlockRegistry[block.type as BlockType];
  if (!Component) {
    return (
      <div className="bg-slate-50 border-3 border-dashed border-slate-300 p-8 rounded-neo flex flex-col items-center justify-center text-slate-400 gap-2 my-4">
        <AlertTriangle className="w-8 h-8 opacity-20" />
        <p className="text-[10px] font-black uppercase tracking-widest">Broken Frame: {block.type || 'Unknown'}</p>
        <span className="text-[8px] opacity-60">Block type not found in projector registry.</span>
      </div>
    );
  }
  return <Component {...block} />;
}
