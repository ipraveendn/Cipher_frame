import React from 'react';

interface EmptyStateProps {
  icon: React.ReactNode;
  title: string;
  description?: string;
  action?: React.ReactNode;
  className?: string;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon,
  title,
  description,
  action,
  className = '',
}) => {
  return (
    <div
      className={`flex flex-col items-center justify-center text-center p-8 border border-dashed border-[#E2E8F0] rounded-xl bg-[#F8FAFC]/50 ${className}`}
    >
      <div className="w-11 h-11 rounded-full bg-white border border-[#E2E8F0] shadow-2xs flex items-center justify-center text-[#64748B] mb-3">
        {icon}
      </div>
      <h4 className="text-sm font-semibold text-[#111827]">{title}</h4>
      {description && (
        <p className="text-xs text-[#64748B] mt-1 max-w-sm leading-relaxed">
          {description}
        </p>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
};
