import React from 'react';

interface TextAreaProps extends React.TextareaHTMLAttributes<HTMLTextAreaElement> {
  label?: string;
  helperText?: string;
  error?: string;
  showCharCount?: boolean;
  maxChars?: number;
}

export const TextArea: React.FC<TextAreaProps> = ({
  label,
  helperText,
  error,
  showCharCount = true,
  maxChars = 50000,
  value,
  id,
  className = '',
  rows = 4,
  ...props
}) => {
  const currentLength = typeof value === 'string' ? value.length : 0;
  const inputId = id || label?.toLowerCase().replace(/\s+/g, '-');

  return (
    <div className="w-full">
      {label && (
        <div className="flex items-center justify-between mb-1.5">
          <label htmlFor={inputId} className="block text-xs font-semibold text-[#111827]">
            {label}
          </label>
          {showCharCount && (
            <span className="text-[11px] text-[#64748B]">
              {currentLength.toLocaleString()} {maxChars ? `/ ${maxChars.toLocaleString()}` : ''} chars
            </span>
          )}
        </div>
      )}
      <textarea
        id={inputId}
        value={value}
        rows={rows}
        className={`w-full px-3.5 py-2.5 bg-white text-sm text-[#111827] placeholder:text-[#94A3B8] border rounded-lg transition-colors outline-none focus:ring-2 focus:ring-teal-600 focus:border-teal-600 disabled:bg-[#F8FAFC] disabled:text-[#94A3B8] ${
          error ? 'border-red-300 focus:ring-red-500 focus:border-red-500' : 'border-[#E2E8F0]'
        } ${className}`}
        {...props}
      />
      {error ? (
        <p className="text-xs text-red-600 mt-1">{error}</p>
      ) : helperText ? (
        <p className="text-xs text-[#64748B] mt-1">{helperText}</p>
      ) : null}
    </div>
  );
};
