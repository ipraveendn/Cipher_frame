import React from 'react';
import { Logo } from '../icons/Logo';
import { Shield, Key, Binary } from 'lucide-react';

export const Footer: React.FC = () => {
  return (
    <footer className="mt-auto bg-white border-t border-[#E2E8F0] py-6 sm:py-8">
      <div className="max-w-[1280px] mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
          {/* Left Brand & Tagline */}
          <div className="flex items-center gap-2.5">
            <Logo size={22} />
            <div className="text-xs text-[#64748B]">
              <span className="font-semibold text-[#111827]">CipherFrame</span> •{' '}
              <span>Private information. Hidden in plain sight.</span>
            </div>
          </div>

          {/* Center Academic Notice */}
          <div className="text-[11px] text-[#64748B] text-center">
            College Major Project • Initial 30% Milestone Prototype
          </div>

          {/* Right Architecture Specs */}
          <div className="flex items-center gap-3 text-[11px] text-[#64748B]">
            <span className="inline-flex items-center gap-1">
              <Shield className="w-3 h-3 text-[#0F766E]" /> AES-256-GCM
            </span>
            <span className="inline-flex items-center gap-1">
              <Key className="w-3 h-3 text-[#0F766E]" /> Scrypt KDF
            </span>
            <span className="inline-flex items-center gap-1">
              <Binary className="w-3 h-3 text-[#2563EB]" /> 1-LSB Spatial
            </span>
          </div>
        </div>
      </div>
    </footer>
  );
};
