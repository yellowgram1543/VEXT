"use client";

import React from "react";
import { Flame, Menu } from "lucide-react";
import ProgressBar from "@/components/ProgressBar";
import { useProgress } from "@/components/ProgressContext";

interface TopNavProps {
  topicTitle?: string;
  currentStage?: string;
  progress?: number;
}

const STAGE_STEPS: Record<string, string> = {
  Understand: "1",
  Reinforce: "2",
  Practice: "3",
  Test: "4",
  Apply: "5",
};

const TopNav = ({
  topicTitle: propTopicTitle,
  currentStage: propCurrentStage,
}: TopNavProps) => {
  const { totalMastery, streak: globalStreak, contextualInfo, setMobileNavOpen } =
    useProgress();

  const topicTitle = contextualInfo.topicTitle || propTopicTitle;
  const currentStage = contextualInfo.currentStage || propCurrentStage;
  const totalStages = contextualInfo.totalStages ?? 5;
  const stepNumber = currentStage ? STAGE_STEPS[currentStage] || "1" : "";
  const displayTitle = topicTitle || "Dashboard";

  return (
    <nav className="fixed top-0 right-0 left-0 md:left-[var(--sidebar-width)] z-40 h-[var(--topnav-h)] bg-white border-b-3 border-brand-dark flex items-center px-4 md:px-8 transition-[left] duration-300">
      <div className="w-full flex items-center justify-between gap-3 md:gap-6 min-w-0">
        {/* Left: Mobile drawer trigger + Topic / Page Title */}
        <div className="flex items-center gap-2.5 flex-1 min-w-0">
          <button
            type="button"
            onClick={() => setMobileNavOpen(true)}
            aria-label="Open navigation menu"
            className="md:hidden min-w-[44px] min-h-[44px] -ml-2 flex items-center justify-center rounded-neo hover:bg-slate-100 text-brand-dark shrink-0"
          >
            <Menu className="w-5 h-5" />
          </button>

          <span
            title={displayTitle}
            className="font-heading font-black text-base md:text-lg text-brand-dark truncate min-w-0"
          >
            {displayTitle}
          </span>
        </div>

        {/* Middle: Stage chip (single source of truth) */}
        {currentStage && (
          <div className="hidden sm:flex items-center shrink-0">
            <div className="bg-[#7B287D] text-white px-3 py-1 rounded-neo-sm border-2 border-brand-dark text-xs font-black shadow-[2px_2px_0px_0px_#330C2F] whitespace-nowrap">
              Stage {stepNumber} of {totalStages} · {currentStage}
            </div>
          </div>
        )}

        {/* Right: Global Mastery (>=1280px), Streak, Avatar */}
        <div className="flex items-center gap-2.5 md:gap-4 shrink-0">
          <div className="hidden xl:flex flex-col items-end gap-1 mr-1">
            <span className="text-xs font-black text-brand-dark/70 leading-none">
              Mastery {totalMastery}%
            </span>
            <div className="w-28">
              <ProgressBar progress={totalMastery} size="sm" />
            </div>
          </div>

          <div className="flex items-center gap-1.5 bg-[#FFADAD] text-brand-dark border-3 border-brand-dark px-2.5 sm:px-3.5 py-1.5 rounded-neo shadow-[3px_3px_0px_0px_#330C2F]">
            <Flame className="w-4 h-4 fill-current shrink-0" />
            <span className="font-heading font-black text-xs whitespace-nowrap">
              {globalStreak}
              <span className="hidden sm:inline"> Day Streak</span>
            </span>
          </div>

          <button
            type="button"
            aria-label="Account profile"
            className="relative w-11 h-11 rounded-full border-3 border-brand-dark shadow-[3px_3px_0px_0px_#330C2F] active:translate-x-0.5 active:translate-y-0.5 active:shadow-none transition-all overflow-hidden bg-[#A7C7E7] shrink-0"
          >
            <div className="w-full h-full flex items-center justify-center text-brand-dark font-black text-xs">
              AI
            </div>
          </button>
        </div>
      </div>
    </nav>
  );
};

export default TopNav;
