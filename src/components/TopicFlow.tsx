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
import { STAGE_LABELS, STAGE_DESCRIPTIONS, stagesFor } from '@/lib/constants';
import { cn } from '@/lib/utils';
import { CheckCircle2, Lock, Play, ArrowRight, ArrowLeft, Sparkles, RotateCcw } from 'lucide-react';
import { useProgress } from './ProgressContext';
import Visualizer from './visualizers';
import { GlossaryProvider, type GlossaryEntry } from './GlossaryContext';
import NotesDrawer from './NotesDrawer';
import ChapterOutline from './ChapterOutline';
import { buildChapterOutline } from '@/lib/chapter-outline';
import type { AnswerValue, PublicQuizQuestion, QuizBreakdown } from '@/lib/quiz-grading';

interface TopicFlowProps {
  topic: Topic;
  globalGlossary?: GlossaryEntry[];
  initialHighestStage: StageType;
  initialSolvedPracticeIds?: string[];
  canResetDev?: boolean;
  unlockAll?: boolean;
}

type BlockStatus = 'COMPLETED' | 'ACTIVE' | 'LOCKED';

export default function TopicFlow({
  topic,
  globalGlossary = [],
  initialHighestStage,
  initialSolvedPracticeIds = [],
  canResetDev = false,
  unlockAll = false,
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

  const stages = useMemo(() => stagesFor(topic), [topic]);
  const hasApply = stages.includes(StageType.APPLY);
  const highestIndex = useMemo(() => {
    const idx = stages.indexOf(highestStage);
    return idx === -1 ? stages.length - 1 : idx;
  }, [stages, highestStage]);
  const activeIndex = useMemo(() => {
    const idx = stages.indexOf(activeStage);
    return idx === -1 ? 0 : idx;
  }, [stages, activeStage]);

  useEffect(() => {
    const stageProgress = Math.min(100, Math.round(((highestIndex + 1) / stages.length) * 100));

    setContextualInfo({
      topicTitle: topic.title,
      currentStage: STAGE_LABELS[activeStage],
      progress: stageProgress,
      totalStages: stages.length,
    });

    return () => setContextualInfo({});
  }, [topic.title, highestStage, activeStage, highestIndex, stages.length, setContextualInfo]);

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
      const nextIndex = stages.indexOf(currentStage) + 1;
      if (nextIndex < stages.length && stages.indexOf(newHighest) >= nextIndex) {
        setTimeout(() => {
          setDirection('next');
          setActiveStage(stages[nextIndex]);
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
    const stageIndex = stages.indexOf(stage);
    if (stageIndex < highestIndex) return 'COMPLETED';
    if (stageIndex === highestIndex) return 'ACTIVE';
    return unlockAll ? 'ACTIVE' : 'LOCKED';
  };

  const handleStageClick = (stage: StageType) => {
    const status = getStatus(stage);
    if (status === 'LOCKED') return;
    
    const targetIndex = stages.indexOf(stage);
    setDirection(targetIndex > activeIndex ? 'next' : 'prev');
    setActiveStage(stage);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const renderStageIndicator = () => {
    return (
      <div
        data-testid="stage-stepper"
        className="sticky top-[var(--topnav-h)] z-30 -mx-[var(--page-pad)] px-[var(--page-pad)] bg-white border-b-3 border-brand-dark mb-8"
      >
        <div className="wide-col">
          {/* >= 900px: single row of pills with shrinking connectors (48px height) */}
          <div className="hidden min-[900px]:flex items-center justify-center flex-nowrap h-12 gap-1">
            {stages.map((stage, index) => {
              const status = getStatus(stage);
              const isActive = activeStage === stage;
              return (
                <React.Fragment key={stage}>
                  <button
                    type="button"
                    onClick={() => handleStageClick(stage)}
                    disabled={status === 'LOCKED'}
                    className={cn(
                      "flex items-center gap-1.5 px-3.5 py-1.5 border-2 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-[0.12em] whitespace-nowrap shrink-0 transition-all",
                      isActive
                        ? "bg-[#7B287D] text-white shadow-[2px_2px_0px_0px_#330C2F]"
                        : status === 'COMPLETED'
                          ? "bg-green-100 text-green-800 hover:bg-green-200"
                          : status === 'ACTIVE'
                            ? "bg-white text-brand-dark hover:bg-slate-50"
                            : "bg-gray-100 text-brand-dark/30 border-dashed cursor-not-allowed"
                    )}
                  >
                    {status === 'COMPLETED' ? (
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                    ) : status === 'LOCKED' ? (
                      <Lock className="w-3.5 h-3.5 shrink-0" />
                    ) : (
                      <Play className={cn("w-3 h-3 shrink-0", isActive ? "fill-white" : "fill-brand-dark")} />
                    )}
                    <span>{STAGE_LABELS[stage]}</span>
                  </button>
                  {index < stages.length - 1 && (
                    <div className="h-[2px] flex-1 min-w-[6px] max-w-[28px] bg-brand-dark/15 rounded-full shrink" />
                  )}
                </React.Fragment>
              );
            })}
          </div>

          {/* < 900px: compact numbered circles + current stage name underneath */}
          <div className="flex min-[900px]:hidden flex-col items-center justify-center py-1.5 gap-1">
            <div className="flex items-center justify-center w-full max-w-[320px]">
              {stages.map((stage, index) => {
                const status = getStatus(stage);
                const isActive = activeStage === stage;
                return (
                  <React.Fragment key={stage}>
                    <button
                      type="button"
                      onClick={() => handleStageClick(stage)}
                      disabled={status === 'LOCKED'}
                      aria-label={`${STAGE_LABELS[stage]} (${status.toLowerCase()})`}
                      className={cn(
                        "w-8 h-8 rounded-full border-2 border-brand-dark flex items-center justify-center text-xs font-black shrink-0 transition-all",
                        isActive
                          ? "bg-[#7B287D] text-white shadow-[2px_2px_0px_0px_#330C2F]"
                          : status === 'COMPLETED'
                            ? "bg-green-100 text-green-800"
                            : status === 'ACTIVE'
                              ? "bg-white text-brand-dark"
                              : "bg-gray-100 text-brand-dark/30 border-dashed cursor-not-allowed"
                      )}
                    >
                      {status === 'COMPLETED' ? (
                        <CheckCircle2 className="w-4 h-4" />
                      ) : status === 'LOCKED' ? (
                        <Lock className="w-3.5 h-3.5" />
                      ) : (
                        index + 1
                      )}
                    </button>
                    {index < stages.length - 1 && (
                      <div className="h-[2px] flex-1 bg-brand-dark/20 mx-1" />
                    )}
                  </React.Fragment>
                );
              })}
            </div>
            <span className="text-xs font-heading font-black uppercase tracking-[0.12em] text-brand-dark">
              {STAGE_LABELS[activeStage]}
            </span>
          </div>
        </div>
      </div>
    );
  };

  const renderActiveStage = () => {
    const status = getStatus(activeStage);
    
    return (
      <div key={`${activeStage}-${resetNonce}`} className="animate-in fade-in duration-200">
        <section className="relative">
          {/* Header (plain page header, no outer card border/shadow) */}
          <div className="reading-col pb-6 border-b-3 border-brand-dark/15 flex flex-wrap justify-between items-start gap-4">
            <div className="flex flex-col gap-1">
              <span className="text-xs font-black uppercase tracking-[0.12em] text-brand-dark/55">
                Stage {activeIndex + 1} of {stages.length}
              </span>
              <h2 className="font-heading font-black text-[32px] leading-tight text-brand-dark">
                {STAGE_LABELS[activeStage]}
              </h2>
              <p className="text-sm text-brand-dark/75">
                {STAGE_DESCRIPTIONS[activeStage]}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {unlockAll && (
                <span className="px-3 py-1.5 rounded-neo border-2 border-amber-600 bg-amber-100 text-amber-950 font-black text-xs uppercase tracking-[0.12em]">
                  DEV: all stages unlocked
                </span>
              )}
              <div className={cn(
                "flex items-center gap-2 px-3.5 py-1.5 rounded-neo border-2 border-brand-dark font-black text-xs uppercase tracking-[0.12em]",
                status === 'COMPLETED' ? "bg-green-500 text-white shadow-[3px_3px_0px_0px_#14532d]" :
                "bg-white text-brand-dark shadow-[3px_3px_0px_0px_#330C2F]"
              )}>
                {status === 'COMPLETED' ? <CheckCircle2 className="w-4 h-4" /> : <Sparkles className="w-4 h-4 text-[#7B287D]" />}
                {status === 'COMPLETED' ? "Mastered" : "In Progress"}
              </div>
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
                  hasApply={hasApply}
                  nextChapter={topic.nextChapter}
                  onReviewChapter={() => handleStageClick(StageType.UNDERSTAND)}
                  onSubmitQuiz={handleQuizSubmit}
                  onProceedToApply={() => handleStageClick(StageType.APPLY)}
                />
              </div>
            )}

            {activeStage === StageType.APPLY && hasApply && (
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
          <div className="reading-col border-t-3 border-brand-dark/15 mt-12 pt-6 pb-8 flex flex-col sm:flex-row justify-between items-center gap-4">
            {activeIndex === 0 ? (
              topic.prevChapter ? (
                <button
                  onClick={() => router.push(`/chapters/${topic.prevChapter?.slug.current}`)}
                  className="min-h-[44px] flex items-center gap-2 font-black text-xs uppercase tracking-[0.12em] text-brand-dark/60 hover:text-brand-dark transition-all"
                >
                  <ArrowLeft className="w-4 h-4" /> Previous chapter
                </button>
              ) : (
                <button
                  onClick={() => router.push('/')}
                  className="min-h-[44px] flex items-center gap-2 font-black text-xs uppercase tracking-[0.12em] text-brand-dark/60 hover:text-brand-dark transition-all"
                >
                  <ArrowLeft className="w-4 h-4" /> Dashboard
                </button>
              )
            ) : (
              <button
                onClick={() => handleStageClick(stages[activeIndex - 1])}
                className="min-h-[44px] flex items-center gap-2 font-black text-xs uppercase tracking-[0.12em] text-brand-dark/60 hover:text-brand-dark transition-all"
              >
                <ArrowLeft className="w-4 h-4" /> Previous stage
              </button>
            )}
            
            <div className="flex items-center gap-4">
              <div className="flex gap-2">
                {stages.map((_, i) => (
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
                  className="min-h-[44px] flex items-center gap-1.5 px-3 py-1.5 bg-white border-2 border-brand-dark/30 hover:border-red-600 hover:text-red-700 rounded-neo text-xs font-black uppercase tracking-[0.12em] text-brand-dark/60 transition-all disabled:opacity-40"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  {isResetting ? 'Resetting...' : 'Reset chapter'}
                </button>
              )}
            </div>

            {activeIndex === stages.length - 1 ? (
              topic.nextChapter ? (
                <button
                  onClick={() => router.push(`/chapters/${topic.nextChapter?.slug.current}`)}
                  className="min-h-[44px] flex items-center gap-2 font-black text-xs uppercase tracking-[0.12em] text-[#7B287D] hover:translate-x-1 transition-all"
                >
                  Next chapter <ArrowRight className="w-4 h-4" />
                </button>
              ) : (
                <button
                  onClick={() => router.push('/')}
                  className="min-h-[44px] flex items-center gap-2 font-black text-xs uppercase tracking-[0.12em] text-green-700 hover:translate-x-1 transition-all"
                >
                  Finish <ArrowRight className="w-4 h-4" />
                </button>
              )
            ) : (
              <button
                onClick={() => handleStageClick(stages[activeIndex + 1])}
                disabled={getStatus(stages[activeIndex + 1]) === 'LOCKED'}
                className="min-h-[44px] flex items-center gap-2 font-black text-xs uppercase tracking-[0.12em] text-[#7B287D] hover:translate-x-1 disabled:opacity-0 transition-all"
              >
                Next stage <ArrowRight className="w-4 h-4" />
              </button>
            )}
          </div>
        </section>
      </div>
    );
  };

  return (
    <GlossaryProvider terms={topic.glossary} fallbackTerms={globalGlossary}>
      <div className="w-full pb-8 flex flex-col min-h-screen">
        {renderStageIndicator()}
        {unlockError && (
          <div
            role="alert"
            className="mb-6 bg-red-50 border-3 border-red-600 rounded-neo p-4 shadow-[4px_4px_0px_0px_] flex items-center justify-between gap-4 text-xs font-bold text-red-950"
          >
            <span>{unlockError}</span>
            <button
              onClick={() => setUnlockError(null)}
              className="px-2.5 py-1 bg-white border-2 border-red-600 rounded text-xs font-black uppercase tracking-widest text-red-800 hover:bg-red-100"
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
