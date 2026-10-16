import React from 'react';
import { Card, CardContent } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { StatusBadge } from '../components/ui/StatusBadge';
import { WorkflowStepper } from '../components/ui/WorkflowStepper';
import type { NavigationTab } from '../types';
import { EyeOff, Eye, ArrowRight, Lock, Layers, Cpu } from 'lucide-react';

interface OverviewPageProps {
  onNavigate: (tab: NavigationTab) => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({ onNavigate }) => {
  return (
    <div className="space-y-8 animate-in fade-in duration-200">
      {/* Hero Section */}
      <div className="py-2 sm:py-4">
        <div className="flex items-center gap-2 mb-2">
          <StatusBadge variant="teal" size="sm">
            Milestone 1 • 30% Complete
          </StatusBadge>
          <span className="text-xs text-[#64748B]">Spatial LSB Baseline</span>
        </div>
        <h1 className="text-2xl sm:text-3xl lg:text-4xl font-bold tracking-tight text-[#111827]">
          Secure Image Concealment
        </h1>
        <p className="text-sm sm:text-base text-[#64748B] mt-2 max-w-2xl leading-relaxed">
          Encrypt a private message, embed it within an image and prepare it for recovery by an authorized recipient.
        </p>
      </div>

      {/* Two Prominent Action Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 sm:gap-6">
        {/* Hide Action Card */}
        <Card hoverEffect className="group relative overflow-hidden">
          <div className="absolute top-0 left-0 right-0 h-1 bg-[#0F766E]" />
          <CardContent className="p-6 sm:p-7 flex flex-col justify-between h-full">
            <div>
              <div className="w-10 h-10 rounded-lg bg-[#F0FDFA] border border-[#CCFBF1] flex items-center justify-center text-[#0F766E] mb-4">
                <EyeOff className="w-5 h-5" />
              </div>
              <h2 className="text-lg font-bold text-[#111827]">Hide a Message</h2>
              <p className="text-sm text-[#64748B] mt-1.5 leading-relaxed">
                Prepare an encrypted payload and an image carrier.
              </p>
            </div>
            <div className="mt-6 pt-4 border-t border-[#F1F5F9]">
              <Button
                variant="primary"
                onClick={() => onNavigate('hide')}
                rightIcon={<ArrowRight className="w-4 h-4" />}
                className="w-full sm:w-auto"
              >
                Start Hiding
              </Button>
            </div>
          </CardContent>
        </Card>

        {/* Extract Action Card */}
        <Card hoverEffect className="group relative overflow-hidden">
          <div className="absolute top-0 left-0 right-0 h-1 bg-[#2563EB]" />
          <CardContent className="p-6 sm:p-7 flex flex-col justify-between h-full">
            <div>
              <div className="w-10 h-10 rounded-lg bg-[#EFF6FF] border border-[#DBEAFE] flex items-center justify-center text-[#2563EB] mb-4">
                <Eye className="w-5 h-5" />
              </div>
              <h2 className="text-lg font-bold text-[#111827]">Extract a Message</h2>
              <p className="text-sm text-[#64748B] mt-1.5 leading-relaxed">
                Recover a protected message from a stego image.
              </p>
            </div>
            <div className="mt-6 pt-4 border-t border-[#F1F5F9]">
              <Button
                variant="secondary"
                onClick={() => onNavigate('extract')}
                rightIcon={<ArrowRight className="w-4 h-4" />}
                className="w-full sm:w-auto"
              >
                Extract Message
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Horizontal Workflow Stepper */}
      <div className="space-y-3 pt-2">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-[#111827]">Concealment Pipeline</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Standardized cryptographic and steganographic data flow across carrier media.
            </p>
          </div>
          <span className="text-[11px] font-mono text-[#64748B] hidden sm:inline-block">
            6 Sequential Stages
          </span>
        </div>
        <WorkflowStepper />
      </div>

      {/* Prototype Scope and Context */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
        <div className="p-4 bg-white rounded-xl border border-[#E2E8F0] shadow-2xs">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#111827] mb-1.5">
            <Lock className="w-4 h-4 text-[#0F766E]" />
            <span>Cryptographic Layer</span>
          </div>
          <p className="text-xs text-[#64748B] leading-relaxed">
            AES-256-GCM authenticated encryption with Scrypt key derivation (128-bit salt and 96-bit unique nonce).
          </p>
        </div>

        <div className="p-4 bg-white rounded-xl border border-[#E2E8F0] shadow-2xs">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#111827] mb-1.5">
            <Layers className="w-4 h-4 text-[#2563EB]" />
            <span>Spatial Embedding Layer</span>
          </div>
          <p className="text-xs text-[#64748B] leading-relaxed">
            Reversible 1-LSB baseline with row-major RGB ordering and lossless PNG container serialization.
          </p>
        </div>

        <div className="p-4 bg-white rounded-xl border border-[#E2E8F0] shadow-2xs">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#111827] mb-1.5">
            <Cpu className="w-4 h-4 text-[#0F766E]" />
            <span>Milestone Scope</span>
          </div>
          <p className="text-xs text-[#64748B] leading-relaxed">
            Establishes the working sender-receiver pipeline and quality metrics. Deep learning adaptive region selection is planned for Phase 2.
          </p>
        </div>
      </div>
    </div>
  );
};
