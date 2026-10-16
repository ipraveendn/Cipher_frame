import React from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { StatusBadge } from '../components/ui/StatusBadge';
import {
  Shield,
  Key,
  Binary,
  Cpu,
  Brain,
  CheckCircle2,
  Clock,
} from 'lucide-react';

export const AboutPage: React.FC = () => {
  return (
    <div className="space-y-8 animate-in fade-in duration-200">
      <PageHeader
        title="About Project"
        description="Academic research background, progressive engineering methodology, and development roadmap."
        badge={<StatusBadge variant="neutral">Major Project 2026</StatusBadge>}
      />

      {/* Title Card */}
      <Card>
        <CardContent className="p-6 sm:p-7 space-y-3">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-bold text-[#0F766E] uppercase tracking-wider bg-[#F0FDFA] px-2.5 py-1 rounded-full border border-[#CCFBF1]">
              College Major Project
            </span>
            <span className="text-xs text-[#64748B]">B.Tech Capstone Research</span>
          </div>
          <h2 className="text-lg sm:text-xl font-bold text-[#111827] leading-snug">
            Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment
          </h2>
          <p className="text-xs sm:text-sm text-[#64748B] leading-relaxed max-w-3xl">
            An investigation into combining authenticated modern cryptosystems with spatial steganography, progressing toward deep learning-driven adaptive cost matrix generation to achieve robust imperceptibility and resistance to statistical steganalysis.
          </p>
        </CardContent>
      </Card>

      {/* Problem Statement and Objectives */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card>
          <CardContent className="p-6 space-y-3">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Shield className="w-4 h-4 text-[#0F766E]" />
              <span>Problem Statement</span>
            </div>
            <p className="text-xs text-[#64748B] leading-relaxed">
              Standard spatial steganography embeds secret data uniformly across an image. When bits are placed in smooth, homogeneous areas (such as clear sky or flat surfaces), local pixel correlations are disturbed. Modern statistical and machine learning steganalysers readily detect these anomalies, compromising the confidential communication channel.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-6 space-y-3">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Cpu className="w-4 h-4 text-[#2563EB]" />
              <span>Core Research Objectives</span>
            </div>
            <ul className="text-xs text-[#64748B] space-y-2 leading-relaxed">
              <li className="flex items-start gap-2">
                <span className="text-[#0F766E] font-bold">•</span>
                <span>Deploy authenticated AES-256-GCM encryption with Scrypt password-based key derivation.</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-[#0F766E] font-bold">•</span>
                <span>Construct a reversible spatial embedding baseline with lossless PNG container transmission.</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-[#0F766E] font-bold">•</span>
                <span>Quantify perceptual degradation via empirical MSE, PSNR, SSIM, and Bits Per Pixel metrics.</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-[#0F766E] font-bold">•</span>
                <span>Progress toward CNN-driven adaptive cost mapping to restrict embedding to high-entropy edge textures.</span>
              </li>
            </ul>
          </CardContent>
        </Card>
      </div>

      {/* High-Level System Architecture Diagram */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-[#111827]">
            System Architecture & Data Pipeline
          </h3>
          <span className="text-xs text-[#64748B]">Three-Tier Engineering Model</span>
        </div>

        <Card>
          <CardContent className="p-6">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* Tier 1 */}
              <div className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-[#0F766E] uppercase">Tier 01</span>
                  <Key className="w-4 h-4 text-[#0F766E]" />
                </div>
                <h4 className="text-xs font-semibold text-[#111827]">Cryptographic Security</h4>
                <p className="text-[11px] text-[#64748B] leading-relaxed">
                  User passphrase + 128-bit salt derived through Scrypt KDF into a 256-bit key. Plaintext encrypted with AES-256-GCM generating 16-byte authentication tag.
                </p>
              </div>

              {/* Tier 2 */}
              <div className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-[#2563EB] uppercase">Tier 02</span>
                  <Binary className="w-4 h-4 text-[#2563EB]" />
                </div>
                <h4 className="text-xs font-semibold text-[#111827]">Spatial Carrier Mapping</h4>
                <p className="text-[11px] text-[#64748B] leading-relaxed">
                  Payload serialized into 40-byte AISTEG binary header. Encoded into 1-LSB of 24-bit RGB pixel stream in deterministic row-major order.
                </p>
              </div>

              {/* Tier 3 */}
              <div className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-[#64748B] uppercase">Tier 03</span>
                  <Brain className="w-4 h-4 text-[#64748B]" />
                </div>
                <h4 className="text-xs font-semibold text-[#111827]">Adaptive AI Selection (Next)</h4>
                <p className="text-[11px] text-[#64748B] leading-relaxed">
                  Wavelet residual / CNN model calculates spatial complexity map to assign distortion costs, prioritizing noisy texture regions over smooth contours.
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Progressive Roadmap & Milestones */}
      <div className="space-y-3">
        <h3 className="text-sm font-semibold text-[#111827]">
          Progressive Project Milestones
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Milestone 1 */}
          <div className="p-5 bg-white rounded-xl border-t-4 border-t-[#0F766E] border border-[#E2E8F0] shadow-2xs space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-[#0F766E]">Milestone 1 (30%)</span>
              <StatusBadge variant="green" size="sm" icon={<CheckCircle2 className="w-3 h-3" />}>
                Completed
              </StatusBadge>
            </div>
            <h4 className="text-xs font-semibold text-[#111827]">
              Baseline Cryptography & Embedding
            </h4>
            <ul className="text-[11px] text-[#64748B] space-y-1.5 leading-normal">
              <li>• AES-256-GCM + Scrypt KDF</li>
              <li>• Versioned AISTEG Binary Header</li>
              <li>• Reversible 1-LSB Spatial Engine</li>
              <li>• Lossless PNG Container Verification</li>
              <li>• Empirical Metrics (PSNR, SSIM, MSE, BPP)</li>
              <li>• FastAPI REST API & Single-Page React Web Application</li>
            </ul>
          </div>

          {/* Milestone 2 */}
          <div className="p-5 bg-white rounded-xl border-t-4 border-t-[#2563EB] border border-[#E2E8F0] shadow-2xs space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-[#2563EB]">Milestone 2 (30%)</span>
              <StatusBadge variant="blue" size="sm" icon={<Clock className="w-3 h-3" />}>
                Planned Next
              </StatusBadge>
            </div>
            <h4 className="text-xs font-semibold text-[#111827]">
              AI Adaptive Region Selection
            </h4>
            <ul className="text-[11px] text-[#64748B] space-y-1.5 leading-normal">
              <li>• High-Frequency Edge Feature Mapping</li>
              <li>• CNN Cost Matrix Generation</li>
              <li>• Syndrome-Trellis Codes (STC) Embedding</li>
              <li>• Content-Adaptive Embedding (S-UNIWARD)</li>
              <li>• Steganalysis Evasion Benchmarking</li>
            </ul>
          </div>

          {/* Milestone 3 */}
          <div className="p-5 bg-white rounded-xl border-t-4 border-t-[#64748B] border border-[#E2E8F0] shadow-2xs space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-[#64748B]">Milestone 3 (40%)</span>
              <StatusBadge variant="neutral" size="sm">
                Final Scope
              </StatusBadge>
            </div>
            <h4 className="text-xs font-semibold text-[#111827]">
              Steganalysis Defense & Robustness
            </h4>
            <ul className="text-[11px] text-[#64748B] space-y-1.5 leading-normal">
              <li>• Benchmarking against Spatial Rich Models (SRM)</li>
              <li>• Adversarial testing vs Xu-Net & Yedroudj-Net</li>
              <li>• Channel Noise & Compression Robustness</li>
              <li>• BOSSbase & BOWS2 Dataset Benchmarking</li>
              <li>• Capstone Project Thesis Defense</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
