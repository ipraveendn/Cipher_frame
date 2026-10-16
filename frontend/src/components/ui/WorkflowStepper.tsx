import React from 'react';
import {
  FileText,
  KeyRound,
  Binary,
  ArrowRightLeft,
  Search,
  ShieldCheck,
} from 'lucide-react';

export const WorkflowStepper: React.FC<{ className?: string }> = ({ className = '' }) => {
  const steps = [
    {
      num: 1,
      title: 'Prepare Message',
      desc: 'UTF-8 plaintext data',
      icon: <FileText className="w-4 h-4 text-[#0F766E]" />,
    },
    {
      num: 2,
      title: 'Encrypt Payload',
      desc: 'AES-256-GCM + Scrypt KDF',
      icon: <KeyRound className="w-4 h-4 text-[#0F766E]" />,
    },
    {
      num: 3,
      title: 'Embed in Image',
      desc: 'Reversible 1-LSB spatial mapping',
      icon: <Binary className="w-4 h-4 text-[#0F766E]" />,
    },
    {
      num: 4,
      title: 'Transfer PNG',
      desc: 'Lossless bit-exact container',
      icon: <ArrowRightLeft className="w-4 h-4 text-[#2563EB]" />,
    },
    {
      num: 5,
      title: 'Extract Payload',
      desc: 'AISTEG header signature check',
      icon: <Search className="w-4 h-4 text-[#0F766E]" />,
    },
    {
      num: 6,
      title: 'Authenticate & Decrypt',
      desc: 'Tag verification & plaintext output',
      icon: <ShieldCheck className="w-4 h-4 text-[#0F766E]" />,
    },
  ];

  return (
    <div className={`w-full ${className}`}>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
        {steps.map((step) => (
          <div
            key={step.num}
            className="p-3.5 bg-white rounded-xl border border-[#E2E8F0] shadow-2xs flex flex-col justify-between relative group hover:border-[#CBD5E1] transition-all"
          >
            <div>
              <div className="flex items-center justify-between mb-2">
                <span className="text-[10px] font-bold text-[#0F766E] uppercase tracking-wider bg-[#F0FDFA] px-2 py-0.5 rounded-full border border-[#CCFBF1]">
                  Step 0{step.num}
                </span>
                <div className="p-1 rounded bg-[#F8FAFC] border border-[#E2E8F0]">
                  {step.icon}
                </div>
              </div>
              <h4 className="text-xs font-semibold text-[#111827] leading-snug">
                {step.title}
              </h4>
              <p className="text-[11px] text-[#64748B] mt-1 leading-normal">
                {step.desc}
              </p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
