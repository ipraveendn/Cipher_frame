import React from 'react';

interface StatusBadgeProps {
  children: React.ReactNode;
  variant?: 'teal' | 'neutral' | 'blue' | 'green' | 'amber' | 'red';
  size?: 'sm' | 'md';
  icon?: React.ReactNode;
  className?: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  children,
  variant = 'neutral',
  size = 'md',
  icon,
  className = '',
}) => {
  const variantStyles = {
    teal: 'bg-[#F0FDFA] text-[#0F766E] border-[#CCFBF1]',
    neutral: 'bg-[#F1F5F9] text-[#475569] border-[#E2E8F0]',
    blue: 'bg-[#EFF6FF] text-[#2563EB] border-[#DBEAFE]',
    green: 'bg-[#ECFDF5] text-[#059669] border-[#A7F3D0]',
    amber: 'bg-[#FFFBEB] text-[#D97706] border-[#FDE68A]',
    red: 'bg-[#FEF2F2] text-[#DC2626] border-[#FECACA]',
  };

  const sizeStyles = {
    sm: 'text-xs px-2 py-0.5 gap-1',
    md: 'text-xs px-2.5 py-1 gap-1.5 font-medium',
  };

  return (
    <span
      className={`inline-flex items-center rounded-full border tracking-normal ${variantStyles[variant]} ${sizeStyles[size]} ${className}`}
    >
      {icon && <span className="flex-shrink-0">{icon}</span>}
      <span>{children}</span>
    </span>
  );
};
