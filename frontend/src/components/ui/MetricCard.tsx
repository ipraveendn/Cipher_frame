import React from 'react';
import { HelpCircle } from 'lucide-react';

interface MetricCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  tooltip?: string;
  accent?: 'teal' | 'blue' | 'neutral';
  className?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  subtext,
  tooltip,
  accent = 'neutral',
  className = '',
}) => {
  const accentText = {
    teal: 'text-[#0F766E]',
    blue: 'text-[#2563EB]',
    neutral: 'text-[#111827]',
  };

  return (
    <div className={`p-4 bg-white rounded-xl border border-[#E2E8F0] shadow-2xs ${className}`}>
      <div className="flex items-center justify-between gap-2 mb-1.5">
        <span className="text-[11px] font-semibold text-[#64748B] uppercase tracking-wider">
          {label}
        </span>
        {tooltip && (
          <div className="group relative cursor-pointer" tabIndex={0} aria-label={tooltip}>
            <HelpCircle className="w-3.5 h-3.5 text-[#94A3B8] group-hover:text-[#64748B]" />
            <div className="absolute right-0 bottom-full mb-1.5 hidden group-hover:block group-focus:block z-20 w-48 p-2 bg-[#1E293B] text-white text-[11px] rounded shadow-md leading-normal pointer-events-none">
              {tooltip}
            </div>
          </div>
        )}
      </div>
      <div className={`text-xl sm:text-2xl font-bold tracking-tight ${accentText[accent]}`}>
        {value}
      </div>
      {subtext && <div className="text-xs text-[#64748B] mt-1">{subtext}</div>}
    </div>
  );
};
