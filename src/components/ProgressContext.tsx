'use client';

import React, { createContext, useContext, ReactNode, useState } from 'react';
import { isChapterLocked as checkIsLocked } from '@/lib/progress-utils';

interface ContextualInfo {
  topicTitle?: string;
  currentStage?: string;
  progress?: number;
  totalStages?: number;
}

interface ProgressContextType {
  totalMastery: number;
  streak: number;
  contextualInfo: ContextualInfo;
  setContextualInfo: (info: ContextualInfo) => void;
  isChapterLocked: (chapterId: string) => boolean;
  mobileNavOpen: boolean;
  setMobileNavOpen: (open: boolean) => void;
}

const ProgressContext = createContext<ProgressContextType | undefined>(undefined);

export function useProgress() {
  const context = useContext(ProgressContext);
  if (context === undefined) {
    throw new Error('useProgress must be used within a ProgressProvider');
  }
  return context;
}

interface ProgressProviderProps {
  children: ReactNode;
  modules: any[];
  progressData: any[];
  streak?: number;
  unlockAll?: boolean;
}

export default function ProgressProvider({
  children,
  modules,
  progressData,
  streak = 0,
  unlockAll = false,
}: ProgressProviderProps) {
  const [contextualInfo, setContextualInfo] = useState<ContextualInfo>({});
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const isChapterLocked = (chapterId: string) => {
    return checkIsLocked(chapterId, modules, progressData, unlockAll);
  };

  // Calculate total mastery based on completedAt
  const allChapters = modules.flatMap(m => m.chapters || []);
  const totalChaptersAcrossAllModules = allChapters.length;
  const completedChapterIds = new Set(
    progressData.filter(p => p.completedAt).map(p => p.chapterId)
  );
  const totalCompletedChapters = Array.from(completedChapterIds).length;
  
  const totalMastery = totalChaptersAcrossAllModules > 0 
    ? Math.round((totalCompletedChapters / totalChaptersAcrossAllModules) * 100) 
    : 0;

  return (
    <ProgressContext.Provider value={{ 
      totalMastery, 
      streak, 
      contextualInfo, 
      setContextualInfo,
      isChapterLocked,
      mobileNavOpen,
      setMobileNavOpen,
    }}>
      {children}
    </ProgressContext.Provider>
  );
}
