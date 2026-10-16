import React from 'react';

interface LogoProps {
  className?: string;
  size?: number;
}

export const Logo: React.FC<LogoProps> = ({ className = '', size = 32 }) => {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 32 32"
      width={size}
      height={size}
      fill="none"
      className={className}
    >
      {/* Outer Shield Contour */}
      <path
        d="M16 3L5 7.5V15C5 22.5 9.7 29.5 16 31C22.3 29.5 27 22.5 27 15V7.5L16 3Z"
        fill="#F0FDFA"
        stroke="#0F766E"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      {/* Steganographic Carrier Matrix Pixels */}
      <rect x="10" y="11" width="3" height="3" rx="0.5" fill="#0F766E" />
      <rect x="15" y="11" width="3" height="3" rx="0.5" fill="#2563EB" />
      <rect x="20" y="11" width="3" height="3" rx="0.5" fill="#0F766E" opacity="0.4" />

      <rect x="10" y="16" width="3" height="3" rx="0.5" fill="#2563EB" opacity="0.5" />
      <rect x="15" y="16" width="3" height="3" rx="0.5" fill="#0F766E" />
      <rect x="20" y="16" width="3" height="3" rx="0.5" fill="#2563EB" />

      <rect x="10" y="21" width="3" height="3" rx="0.5" fill="#0F766E" opacity="0.3" />
      <rect x="15" y="21" width="3" height="3" rx="0.5" fill="#2563EB" opacity="0.4" />
      <rect x="20" y="21" width="3" height="3" rx="0.5" fill="#0F766E" />
    </svg>
  );
};
