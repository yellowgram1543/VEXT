'use client';

import React, { useEffect, useState, useMemo } from 'react';
import { useRouter } from 'next/navigation';
import { StageType } from '@prisma/client';
import { Topic } from '@/types';
import UnderstandCell from './stages/UnderstandCell';
import ReinforceCell from './stages/ReinforceCell';
import PracticeCell from './stages/PracticeCell';
import QuizCell from './stages/QuizCell';
import ApplyCell from './stages/ApplyCell';
import { STAGE_ORDER, STAGE_LABELS } from '@/lib/constants';
import { cn } from '@/lib/utils';
import { CheckCircle2, Lock, Play, ArrowRight, ArrowLeft, Sparkles, RotateCcw } from 'lucide-react';
import { useProgress } from './ProgressContext';
import Visualizer from './visualizers';
import { GlossaryProvider } from './GlossaryContext';
import NotesDrawer from './NotesDrawer';
import ChapterOutline from './ChapterOutline';
import { buildChapterOutline } from '@/lib/chapter-outline';
import type { AnswerValue, PublicQuizQuestion, QuizBreakdown } from '@/lib/quiz-grading';

interface TopicFlowProps {
  topic: Topic;
  initialHighestStage: StageType;
  initialSolvedPracticeIds?: string[];
  canResetDev?: boolean;
}

type BlockStatus = 'COMPLETED' | 'ACTIVE' | 'LOCKED';

export default function TopicFlow({
  topic,
  initialHighestStage,
  initialSolvedPracticeIds = [],
  canResetDev = false,
}: TopicFlowProps) {
  const router = useRouter();
  const { setContextualInfo } = useProgress();
  const [highestStage, setHighestStage] = useState<StageType>(initialHighestStage);
  const [activeStage, setActiveStage] = useState<StageType>(initialHighestStage);
  const [isUnlocking, setIsUnlocking] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [resetNonce, setResetNonce] = useState(0);
  const [unlockError, setUnlockError] = useState<string | null>(null);
  const [, setDirection] = useState<'next' | 'prev'>('next');

  const highestIndex = useMemo(() => STAGE_ORDER.indexOf(highestStage), [highestStage]);
  const activeIndex = useMemo(() => STAGE_ORDER.indexOf(activeStage), [activeStage]);

  useEffect(() => {
    const stageProgress = Math.min(100, (highestIndex + 1) * 20);
    
    setContextualInfo({
      topicTitle: topic.title,
      currentStage: STAGE_LABELS[activeStage],
      progress: stageProgress
    });

    return () => setContextualInfo({});
  }, [topic.title, highestStage, activeStage, highestIndex, setContextualInfo]);

  const handleUnlock = async (currentStage: StageType, answers?: Record<string, AnswerValue>) => {
    if (isUnlocking) return;
    
    setIsUnlocking(true);
    setUnlockError(null);
    try {
      // The server decides what unlocks. For the quiz we send the raw answers
      // and the server grades them; we never send a score.
      const response = await fetch(`/api/progress/${topic._id}/unlock`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ currentStage, answers }),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        const message = data.error || `Unlock refused (${response.status})`;
        setUnlockError(message);
        console.warn('Unlock refused:', message);
        return;
      }

      const data = await response.json();
      const newHighest: StageType = data.highestStage;
      setHighestStage(newHighest);

      // Only move forward if the server actually unlocked the next stage
      // (e.g. a failed quiz keeps the learner on TEST).
      const nextIndex = STAGE_ORDER.indexOf(currentStage) + 1;
      if (nextIndex < STAGE_ORDER.length && STAGE_ORDER.indexOf(newHighest) >= nextIndex) {
        setTimeout(() => {
          setDirection('next');
          setActiveStage(STAGE_ORDER[nextIndex]);
        }, 1500); // Small delay to show completion state
      }
      router.refresh();
    } catch (error) {
      console.error('Failed to unlock stage:', error);
    } finally {
      setIsUnlocking(false);
    }
  };

  const handleQuizSubmit = async (
    answers: Record<string, AnswerValue>
  ): Promise<{ score: number; passed: boolean; breakdown: QuizBreakdown } | null> => {
    setIsUnlocking(true);
    try {
      const response = await fetch(`/api/progress/${topic._id}/unlock`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ currentStage: StageType.TEST, answers }),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        const message = data.error || `Quiz unlock refused (${response.status})`;
        setUnlockError(message);
        console.warn('Quiz unlock refused:', message);
        return null;
      }

      const data = await response.json();
      if (data.highestStage) {
        setHighestStage(data.highestStage as StageType);
      }
      router.refresh();
      return data.quiz ?? null;
    } catch (error) {
      console.error('Failed to submit quiz:', error);
      return null;
    } finally {
      setIsUnlocking(false);
    }
  };

  const handleResetChapter = async () => {
    if (isResetting) return;
    setIsResetting(true);
    try {
      const response = await fetch(`/api/progress/${topic._id}`, {
        method: 'DELETE',
      });
      if (!response.ok) return;
      setHighestStage(StageType.UNDERSTAND);
      setActiveStage(StageType.UNDERSTAND);
      setResetNonce((n) => n + 1);
      router.refresh();
    } catch (error) {
      console.error('Failed to reset chapter:', error);
    } finally {
      setIsResetting(false);
    }
  };

  const getStatus = (stage: StageType): BlockStatus => {
    const stageIndex = STAGE_ORDER.indexOf(stage);
    if (stageIndex < highestIndex) return 'COMPLETED';
    if (stageIndex === highestIndex) return 'ACTIVE';
    return 'LOCKED';
  };

  const handleStageClick = (stage: StageType) => {
    const status = getStatus(stage);
    if (status === 'LOCKED') return;
    
    const targetIndex = STAGE_ORDER.indexOf(stage);
    setDirection(targetIndex > activeIndex ? 'next' : 'prev');
    setActiveStage(stage);
  };

  const renderStageIndicator = () => {
    return (
      <div className="flex items-center justify-center gap-2 md:gap-4 mb-12 flex-wrap bg-white/50 backdrop-blur-md p-4 rounded-neo border-3 border-brand-dark sticky top-24 z-30 shadow-[6px_6px_0px_0px_#330C2F]">
        {STAGE_ORDER.map((stage, index) => {
          const status = getStatus(stage);
          const isActive = activeStage === stage;
          return (
            <div key={stage} className="flex items-center gap-2">
              <button 
                onClick={() => handleStageClick(stage)}
                disabled={status === 'LOCKED'}
                className={cn(
                  "flex items-center gap-2 px-4 py-2 border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-[10px] md:text-xs tracking-widest transition-all",
                  isActive ? "bg-[#7B287D] text-white shadow-[4px_4px_0px_0px_#330C2F] translate-x-[-2px] translate-y-[-2px]" :
                  status === 'COMPLETED' ? "bg-green-100 text-green-700 hover:bg-green-200" :
                  status === 'ACTIVE' ? "bg-white text-brand-dark hover:bg-slate-50" :
                  "bg-gray-100 text-brand-dark/20 border-dashed cursor-not-allowed"
                )}
              >
                {status === 'COMPLETED' ? <CheckCircle2 className="w-4 h-4" /> :
                 status === 'LOCKED' ? <Lock className="w-4 h-4" /> :
                 <Play className={cn("w-3 h-3", isActive ? "fill-white" : "fill-brand-dark")} />}
                <span className="hidden sm:inline">{STAGE_LABELS[stage]}</span>
              </button>
              {index < STAGE_ORDER.length - 1 && (
                <div className="h-[2px] w-2 md:w-4 bg-brand-dark/10 rounded-full" />
              )}
            </div>
          );
        })}
      </div>
    );
  };

  const renderActiveStage = () => {
    const status = getStatus(activeStage);
    
    return (
      <div key={`${activeStage}-${resetNonce}`} className="animate-in fade-in slide-in-from-bottom-8 duration-500">
        <section className="relative border-3 border-brand-dark rounded-neo shadow-[12px_12px_0px_0px_#330C2F] overflow-hidden bg-white">
          {/* Header */}
          <div className={cn(
            "px-8 py-6 border-b-3 border-brand-dark flex justify-between items-center",
            activeStage === StageType.UNDERSTAND ? "bg-[#A7C7E7]" :
            activeStage === StageType.REINFORCE ? "bg-[#F1D6FF]" :
            activeStage === StageType.PRACTICE ? "bg-[#CDB4DB]" :
            activeStage === StageType.TEST ? "bg-[#FFC8DD]" : "bg-[#FFADAD]"
          )}>
            <div className="flex flex-col">
              <span className="text-[10px] font-black uppercase tracking-[0.3em] text-brand-dark/40 mb-1">
                Module 0{activeIndex + 1}
              </span>
              <h2 className="font-heading font-black text-2xl uppercase tracking-tighter">
                {STAGE_LABELS[activeStage]}
              </h2>
            </div>
            <div className={cn(
              "flex items-center gap-2 px-4 py-2 rounded-neo border-3 border-brand-dark font-black text-xs uppercase tracking-widest",
              status === 'COMPLETED' ? "bg-green-500 text-white shadow-[4px_4px_0px_0px_#14532d]" :
              "bg-white text-brand-dark shadow-[4px_4px_0px_0px_#330C2F]"
            )}>
              {status === 'COMPLETED' ? <CheckCircle2 className="w-4 h-4" /> : <Sparkles className="w-4 h-4 text-[#7B287D]" />}
              {status === 'COMPLETED' ? "Mastered" : "In Progress"}
            </div>
          </div>

          {/* Content */}
          <div className="pt-8 md:pt-10 pb-8">
            {activeStage === StageType.UNDERSTAND && (() => {
              const outline = buildChapterOutline(topic.understand?.blocks);
              const hasOutline = outline.items.length > 0;
              return (
                <div className={hasOutline ? 'min-[1440px]:grid min-[1440px]:grid-cols-[minmax(0,1fr)_var(--rail-w)] min-[1440px]:gap-8 min-[1440px]:items-start' : ''}>
                  <div className="space-y-8 min-w-0">
                    {hasOutline && (
                      <div className="min-[1440px]:hidden reading-col">
                        <ChapterOutline items={outline.items} totalMinutes={outline.totalMinutes} mode="dropdown" />
                      </div>
                    )}
                    {topic.understand?.visualizer && (
                      <div className="wide-col">
                        <Visualizer 
                          name={topic.understand?.visualizer}
                          data={topic.understand?.visualizerData}
                          title={topic.title}
                        />
                      </div>
                    )}
                    <UnderstandCell 
                      chapterId={topic._id}
                      content={topic.understand?.content || []} 
                      blocks={topic.understand?.blocks}
                      onComplete={() => handleUnlock(StageType.UNDERSTAND)}
                      status={status}
                      loading={isUnlocking}
                    />
                  </div>
                  {hasOutline && (
                    <div className="hidden min-[1440px]:block sticky top-[calc(var(--topnav-h)+64px)]">
                      <ChapterOutline items={outline.items} totalMinutes={outline.totalMinutes} mode="rail" />
                    </div>
                  )}
                </div>
              );
            })()}

            {activeStage === StageType.REINFORCE && (
              <ReinforceCell 
                chapterId={topic._id}
                practices={topic.reinforce?.practices || []} 
                blocks={topic.reinforce?.blocks}
                onComplete={() => handleUnlock(StageType.REINFORCE)}
                status={status}
                loading={isUnlocking}
              />
            )}

            {activeStage === StageType.PRACTICE && (
              <div className="wide-col">
                <PracticeCell 
                  topicId={topic._id} 
                  exercises={topic.practice?.exercises || []}
                  initialSolvedIds={initialSolvedPracticeIds}
                  onComplete={() => handleUnlock(StageType.PRACTICE)}
                  status={status}
                  loading={isUnlocking}
                />
              </div>
            )}

            {activeStage === StageType.TEST && (
              <div className="wide-col">
                <QuizCell
                  questions={(topic.quiz?.questions || []) as unknown as PublicQuizQuestion[]}
                  topicId={topic._id}
                  onSubmitQuiz={handleQuizSubmit}
                  onProceedToApply={() => handleStageClick(StageType.APPLY)}
                />
              </div>
            )}

            {activeStage === StageType.APPLY && (
              <div className="wide-col">
                <ApplyCell 
                  topicId={topic._id} 
                  instruction={topic.apply?.instruction} 
                  initialCode={topic.apply?.initialCode}
                  milestones={topic.apply?.milestones}
                  onComplete={() => handleUnlock(StageType.APPLY)}
                />
              </div>
            )}
          </div>

          {/* Footer Navigation */}
          <div className="bg-slate-50 border-t-3 border-brand-dark p-6 flex flex-col sm:flex-row justify-between items-center gap-4">
            {activeIndex === 0 ? (
              /* First Block: Content */
              topic.prevChapter ? (
                <button
                  onClick={() => router.push(`/chapters/${topic.prevChapter?.slug.current}`)}
                  className="flex items-center gap-2 font-black uppercase text-xs tracking-widest text-brand-dark/40 hover:text-brand-dark transition-all"
                >
                  <ArrowLeft className="w-4 h-4" /> Prev Chapter
                </button>
              ) : (
                <button
                  onClick={() => router.push('/dashboard')}
                  className="flex items-center gap-2 font-black uppercase text-xs tracking-widest text-brand-dark/40 hover:text-brand-dark transition-all"
                >
                  <ArrowLeft className="w-4 h-4" /> Prev Module
                </button>
              )
            ) : (
              /* Intermediate Blocks */
              <button
                onClick={() => handleStageClick(STAGE_ORDER[activeIndex - 1])}
                className="flex items-center gap-2 font-black uppercase text-xs tracking-widest text-brand-dark/40 hover:text-brand-dark transition-all"
              >
                <ArrowLeft className="w-4 h-4" /> Prev Block
              </button>
            )}
            
            <div className="flex items-center gap-4">
              <div className="flex gap-2">
                {STAGE_ORDER.map((_, i) => (
                  <div key={i} className={cn(
                    "w-2 h-2 rounded-full border-2 border-brand-dark transition-all",
                    i === activeIndex ? "w-6 bg-[#7B287D]" : i < highestIndex ? "bg-green-500" : "bg-white"
                  )} />
                ))}
              </div>
              {canResetDev && (
                <button
                  onClick={handleResetChapter}
                  disabled={isResetting}
                  className="flex items-center gap-1.5 px-3 py-1.5 bg-white border-2 border-brand-dark/30 hover:border-red-600 hover:text-red-700 rounded-neo text-[10px] font-black uppercase tracking-widest text-brand-dark/50 transition-all disabled:opacity-40"
                >
                  <RotateCcw className="w-3 h-3" />
                  {isResetting ? 'Resetting...' : 'Reset chapter (dev)'}
                </button>
              )}
            </div>

            {activeIndex === STAGE_ORDER.length - 1 ? (
              /* Last Block: Apply */
              topic.nextChapter ? (
                <button
                  onClick={() => router.push(`/chapters/${topic.nextChapter?.slug.current}`)}
                  className="flex items-center gap-2 font-black uppercase text-xs tracking-widest text-[#7B287D] hover:translate-x-1 transition-all"
                >
                  Next Chapter <ArrowRight className="w-4 h-4" />
                </button>
              ) : (
                <button
                  onClick={() => router.push('/dashboard')}
                  className="flex items-center gap-2 font-black uppercase text-xs tracking-widest text-green-600 hover:translate-x-1 transition-all"
                >
                  Next Module <ArrowRight className="w-4 h-4" />
                </button>
              )
            ) : (
              /* Intermediate Blocks */
              <button
                onClick={() => handleStageClick(STAGE_ORDER[activeIndex + 1])}
                disabled={getStatus(STAGE_ORDER[activeIndex + 1]) === 'LOCKED'}
                className="flex items-center gap-2 font-black uppercase text-xs tracking-widest text-[#7B287D] hover:translate-x-1 disabled:opacity-0 transition-all"
              >
                Next Block <ArrowRight className="w-4 h-4" />
              </button>
            )}
          </div>
        </section>
      </div>
    );
  };

  return (
    <GlossaryProvider terms={topic.glossary}>
      <div className="w-full py-6 md:py-8 flex flex-col min-h-screen">
        {renderStageIndicator()}
        {unlockError && (
          <div
            role="alert"
            className="mb-6 bg-red-50 border-3 border-red-600 rounded-neo p-4 shadow-[6px_6px_0px_0px_#991b1b] flex items-center justify-between gap-4 text-xs font-bold text-red-950"
          >
            <span>{unlockError}</span>
            <button
              onClick={() => setUnlockError(null)}
              className="px-2.5 py-1 bg-white border-2 border-red-600 rounded text-[10px] font-black uppercase tracking-widest text-red-800 hover:bg-red-100"
            >
              Dismiss
            </button>
          </div>
        )}
        {renderActiveStage()}

        <NotesDrawer chapterId={topic._id} chapterTitle={topic.title} />

        {/* Visual background element */}
        <div className="fixed inset-0 -z-10 pointer-events-none opacity-5">
           <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-[#7B287D] rounded-full blur-[128px]" />
           <div className="absolute bottom-1/4 right-1/4 w-96 h-96 bg-[#CDB4DB] rounded-full blur-[128px]" />
        </div>
      </div>
    </GlossaryProvider>
  );
}
