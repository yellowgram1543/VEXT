import React from 'react';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import ProgressBar from './ProgressBar';
import { Module } from '@/types';
import { getModuleCode } from '@/lib/curriculum-parts';

interface ModuleCardProps {
  module: Module;
  progressPercentage: number;
  completedCount: number;
  totalChapters: number;
}

const ModuleCard: React.FC<ModuleCardProps> = ({
  module,
  progressPercentage,
  completedCount,
  totalChapters,
}) => {
  const pct = Math.round(progressPercentage);

  return (
    <Link
      href={`/modules/${module._id}`}
      className="group bg-white border-3 border-brand-dark rounded-neo p-5 sm:p-6 shadow-[4px_4px_0px_0px_#330C2F] neo-brutal-interactive flex flex-col justify-between gap-5 h-full"
    >
      <div className="space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="font-heading font-black text-xs uppercase tracking-[0.12em] text-brand-dark/70 bg-[#A7C7E7]/40 px-2.5 py-1 rounded-neo-sm">
            {getModuleCode(module)}
          </span>
          <span className="inline-flex items-center gap-1 font-heading font-black text-xs text-[#7B287D] group-hover:translate-x-0.5 transition-transform">
            Continue <ArrowRight className="w-3.5 h-3.5" />
          </span>
        </div>

        <h2 className="text-[22px] font-heading font-black text-brand-dark leading-snug group-hover:text-[#7B287D] transition-colors">
          {module.title}
        </h2>

        {module.description && (
          <p className="text-sm font-body text-brand-dark/75 line-clamp-1">
            {module.description}
          </p>
        )}
      </div>

      <div className="space-y-2 pt-2 border-t border-brand-dark/10">
        <div className="flex items-center justify-between text-xs font-bold text-brand-dark/75">
          <span>
            {completedCount}/{totalChapters} chapters · {pct}% mastery
          </span>
        </div>
        <ProgressBar progress={progressPercentage} size="sm" />
      </div>
    </Link>
  );
};

export default ModuleCard;
