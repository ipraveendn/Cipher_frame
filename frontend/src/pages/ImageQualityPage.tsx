import React, { useState } from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { MetricCard } from '../components/ui/MetricCard';
import { UploadDropzone } from '../components/ui/UploadDropzone';
import { StatusBadge } from '../components/ui/StatusBadge';
import { Button } from '../components/ui/Button';
import { TextArea } from '../components/ui/TextArea';
import { PasswordInput } from '../components/ui/PasswordInput';
import { useToast } from '../context/ToastContext';
import { api, ApiError } from '../services/api';
import type {
  UploadedImageDetails,
  MetricsResponse,
  ComparisonResponse,
} from '../types';
import {
  BarChart2,
  AlertCircle,
  Layers,
  Brain,
  TrendingUp,
} from 'lucide-react';

export const ImageQualityPage: React.FC = () => {
  const { showToast } = useToast();

  const [evaluationTab, setEvaluationTab] = useState<'compare' | 'pairwise'>('compare');

  // Pairwise state
  const [coverImage, setCoverImage] = useState<UploadedImageDetails | null>(null);
  const [stegoImage, setStegoImage] = useState<UploadedImageDetails | null>(null);
  const [isComputingPair, setIsComputingPair] = useState(false);
  const [metricsResult, setMetricsResult] = useState<MetricsResponse | null>(null);
  const [pairwiseError, setPairwiseError] = useState<string | null>(null);

  // 3-Way Comparative State
  const [benchmarkCover, setBenchmarkCover] = useState<UploadedImageDetails | null>(null);
  const [benchmarkMessage, setBenchmarkMessage] = useState(
    'CipherFrame Milestone 2 Academic Evaluation: Testing empirical perceptual fidelity between Conventional 1-LSB and AI-guided adaptive image steganography.'
  );
  const [benchmarkPassphrase, setBenchmarkPassphrase] = useState('ResearchPassphrase#2026');
  const [isComparing, setIsComparing] = useState(false);
  const [comparisonResult, setComparisonResult] = useState<ComparisonResponse | null>(null);
  const [compareError, setCompareError] = useState<string | null>(null);

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  const handleComputePairwise = async () => {
    if (!coverImage || !stegoImage) return;

    if (coverImage.width !== stegoImage.width || coverImage.height !== stegoImage.height) {
      const msg = `Image dimensions mismatch: Cover is ${coverImage.width}×${coverImage.height} px, but Stego is ${stegoImage.width}×${stegoImage.height} px.`;
      setPairwiseError(msg);
      showToast({ type: 'error', title: 'Dimension Mismatch', message: msg, duration: 5000 });
      return;
    }

    setIsComputingPair(true);
    setPairwiseError(null);

    try {
      const response = await api.computeMetrics(coverImage.file, stegoImage.file);
      setMetricsResult(response);
      showToast({
        type: 'success',
        title: 'Metrics Computed',
        message: `Analysis complete: PSNR ${response.metrics.psnr_formatted}, SSIM ${response.metrics.ssim_formatted}.`,
        duration: 4000,
      });
    } catch (err: unknown) {
      const msg = err instanceof ApiError ? err.message : 'Failed to compute quality metrics.';
      setPairwiseError(msg);
      showToast({ type: 'error', title: 'Evaluation Failed', message: msg, duration: 5000 });
    } finally {
      setIsComputingPair(false);
    }
  };

  const handleRunComparison = async () => {
    if (!benchmarkCover) return;
    if (!benchmarkMessage.trim() || !benchmarkPassphrase) {
      setCompareError('Secret message and passphrase are required for comparative evaluation.');
      return;
    }

    setIsComparing(true);
    setCompareError(null);

    try {
      const res = await api.compareMethods(
        benchmarkCover.file,
        benchmarkMessage,
        benchmarkPassphrase
      );
      setComparisonResult(res);
      showToast({
        type: 'success',
        title: '3-Way Comparison Complete',
        message: `Evaluated Conventional vs AI Adaptive on identical cover and payload.`,
        duration: 4500,
      });
    } catch (err: unknown) {
      const msg = err instanceof ApiError ? err.message : 'Failed to run comparative evaluation.';
      setCompareError(msg);
      showToast({ type: 'error', title: 'Comparison Failed', message: msg, duration: 5000 });
    } finally {
      setIsComparing(false);
    }
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      <PageHeader
        title="Image Quality & Research Comparison"
        description="Compute real empirical distortion measurements (MSE, PSNR, SSIM, BPP) and compare Conventional 1-LSB vs AI Adaptive embedding."
        badge={<StatusBadge variant="teal">Scientific Evaluation Engine</StatusBadge>}
      />

      {/* Mode Navigation Tabs */}
      <div className="flex border-b border-[#E2E8F0] gap-4">
        <button
          type="button"
          onClick={() => setEvaluationTab('compare')}
          className={`pb-2.5 text-xs font-bold border-b-2 flex items-center gap-2 transition-colors ${
            evaluationTab === 'compare'
              ? 'border-[#0F766E] text-[#0F766E]'
              : 'border-transparent text-[#64748B] hover:text-[#111827]'
          }`}
        >
          <Brain className="w-4 h-4" />
          <span>3-Way Method Comparison (Cover vs Conventional vs AI Adaptive)</span>
          <StatusBadge variant="teal" size="sm">Milestone 2</StatusBadge>
        </button>

        <button
          type="button"
          onClick={() => setEvaluationTab('pairwise')}
          className={`pb-2.5 text-xs font-bold border-b-2 flex items-center gap-2 transition-colors ${
            evaluationTab === 'pairwise'
              ? 'border-[#0F766E] text-[#0F766E]'
              : 'border-transparent text-[#64748B] hover:text-[#111827]'
          }`}
        >
          <BarChart2 className="w-4 h-4" />
          <span>Pairwise Carrier Evaluation</span>
        </button>
      </div>

      {/* ===================================================================== */}
      {/* TAB 1: 3-WAY COMPARATIVE EVALUATION (MILESTONE 2 CORE REQUIREMENT) */}
      {/* ===================================================================== */}
      {evaluationTab === 'compare' && (
        <div className="space-y-6">
          <Card>
            <CardContent className="p-5 sm:p-6 space-y-4">
              <div>
                <h3 className="text-sm font-bold text-[#111827]">
                  Comparative Benchmark Setup
                </h3>
                <p className="text-xs text-[#64748B] mt-0.5">
                  Embeds the exact same message into the exact same cover image using both algorithms to measure empirical differences without bias.
                </p>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <div>
                  <label className="text-xs font-semibold text-[#111827] block mb-2">
                    Cover Image for Benchmark
                  </label>
                  <UploadDropzone
                    onImageSelected={setBenchmarkCover}
                    selectedImage={benchmarkCover}
                    title="Upload benchmark cover image"
                    subtitle="PNG, JPEG or WEBP"
                  />
                </div>

                <div className="space-y-3">
                  <div>
                    <label className="text-xs font-semibold text-[#111827] block mb-1">
                      Identical Benchmark Secret Message
                    </label>
                    <TextArea
                      value={benchmarkMessage}
                      onChange={(e) => setBenchmarkMessage(e.target.value)}
                      rows={3}
                      placeholder="Enter secret message to embed into both..."
                    />
                  </div>

                  <div>
                    <label className="text-xs font-semibold text-[#111827] block mb-1">
                      Encryption Passphrase
                    </label>
                    <PasswordInput
                      value={benchmarkPassphrase}
                      onChange={(e) => setBenchmarkPassphrase(e.target.value)}
                      placeholder="Passphrase"
                    />
                  </div>

                  <Button
                    variant="primary"
                    className="w-full mt-2"
                    disabled={!benchmarkCover || isComparing}
                    onClick={handleRunComparison}
                    isLoading={isComparing}
                    leftIcon={<TrendingUp className="w-4 h-4" />}
                  >
                    Run Comparative Evaluation (Conventional vs AI Adaptive)
                  </Button>
                </div>
              </div>

              {compareError && (
                <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-700">
                  {compareError}
                </div>
              )}
            </CardContent>
          </Card>

          {/* Results Comparison View */}
          {comparisonResult && (
            <div className="space-y-6 animate-in fade-in duration-300">
              {/* 3-Way Image Gallery */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
                {/* 1. Original Cover */}
                <Card className="overflow-hidden">
                  <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                    <span className="text-xs font-bold text-[#111827]">1. Cover Image</span>
                    <StatusBadge variant="neutral" size="sm">Baseline</StatusBadge>
                  </div>
                  <div className="p-3 bg-white flex items-center justify-center">
                    <img
                      src={benchmarkCover?.previewUrl}
                      alt="Original Cover"
                      className="max-h-[200px] w-auto object-contain rounded"
                    />
                  </div>
                  <div className="p-3 bg-[#F8FAFC] border-t border-[#E2E8F0] text-xs space-y-1">
                    <div className="flex justify-between text-[#64748B]">
                      <span>PSNR:</span>
                      <span className="font-bold text-[#111827]">∞ (Reference)</span>
                    </div>
                    <div className="flex justify-between text-[#64748B]">
                      <span>SSIM:</span>
                      <span className="font-bold text-[#111827]">1.00000</span>
                    </div>
                  </div>
                </Card>

                {/* 2. Conventional 1-LSB Stego */}
                <Card className="overflow-hidden">
                  <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                    <span className="text-xs font-bold text-[#111827]">2. Conventional 1-LSB</span>
                    <StatusBadge variant="blue" size="sm">Sequential</StatusBadge>
                  </div>
                  <div className="p-3 bg-white flex items-center justify-center">
                    <img
                      src={comparisonResult.conventional.stego_image_base64}
                      alt="Conventional Stego"
                      className="max-h-[200px] w-auto object-contain rounded"
                    />
                  </div>
                  <div className="p-3 bg-[#F8FAFC] border-t border-[#E2E8F0] text-xs space-y-1">
                    <div className="flex justify-between text-[#64748B]">
                      <span>PSNR:</span>
                      <span className="font-bold text-[#111827]">
                        {comparisonResult.conventional.metrics.psnr_formatted}
                      </span>
                    </div>
                    <div className="flex justify-between text-[#64748B]">
                      <span>SSIM:</span>
                      <span className="font-bold text-[#111827]">
                        {comparisonResult.conventional.metrics.ssim_formatted}
                      </span>
                    </div>
                  </div>
                </Card>

                {/* 3. AI Adaptive 1-LSB Stego */}
                <Card className="overflow-hidden border-[#99F6E4]">
                  <div className="p-3 border-b border-[#CCFBF1] bg-[#F0FDFA] flex justify-between items-center">
                    <span className="text-xs font-bold text-[#0F766E]">3. AI Adaptive Stego</span>
                    <StatusBadge variant="teal" size="sm">AI Guided</StatusBadge>
                  </div>
                  <div className="p-3 bg-white flex items-center justify-center">
                    <img
                      src={comparisonResult.adaptive.stego_image_base64}
                      alt="Adaptive Stego"
                      className="max-h-[200px] w-auto object-contain rounded"
                    />
                  </div>
                  <div className="p-3 bg-[#F0FDFA] border-t border-[#CCFBF1] text-xs space-y-1">
                    <div className="flex justify-between text-[#0F766E]">
                      <span>PSNR:</span>
                      <span className="font-bold text-[#0F766E]">
                        {comparisonResult.adaptive.metrics.psnr_formatted}
                      </span>
                    </div>
                    <div className="flex justify-between text-[#0F766E]">
                      <span>SSIM:</span>
                      <span className="font-bold text-[#0F766E]">
                        {comparisonResult.adaptive.metrics.ssim_formatted}
                      </span>
                    </div>
                  </div>
                </Card>
              </div>

              {/* Rigorous Academic Comparison Table */}
              <Card>
                <div className="p-4 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                  <h3 className="text-xs font-bold text-[#111827]">
                    Comparative Experimental Metrics Table (Identical Cover & Payload)
                  </h3>
                  <span className="text-[11px] font-mono text-[#0F766E]">
                    Payload: {comparisonResult.payload_bytes} bytes ({comparisonResult.message_length_chars} chars)
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-[#F8FAFC] border-b border-[#E2E8F0] text-[#64748B]">
                      <tr>
                        <th className="py-2.5 px-4 font-semibold">Evaluation Metric</th>
                        <th className="py-2.5 px-4 font-semibold">Cover Baseline</th>
                        <th className="py-2.5 px-4 font-semibold">Conventional 1-LSB</th>
                        <th className="py-2.5 px-4 font-semibold text-[#0F766E]">AI Adaptive 1-LSB</th>
                        <th className="py-2.5 px-4 font-semibold">Analysis & Impact</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E8F0]">
                      <tr>
                        <td className="py-2.5 px-4 font-medium text-[#111827]">PSNR (Peak Signal-to-Noise)</td>
                        <td className="py-2.5 px-4 font-mono text-[#64748B]">∞ (Identical)</td>
                        <td className="py-2.5 px-4 font-mono text-[#111827]">{comparisonResult.conventional.metrics.psnr_formatted}</td>
                        <td className="py-2.5 px-4 font-mono font-bold text-[#0F766E]">{comparisonResult.adaptive.metrics.psnr_formatted}</td>
                        <td className="py-2.5 px-4 text-[#64748B]">&gt; 50 dB indicates visual imperceptibility</td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-4 font-medium text-[#111827]">SSIM (Structural Similarity)</td>
                        <td className="py-2.5 px-4 font-mono text-[#64748B]">1.00000</td>
                        <td className="py-2.5 px-4 font-mono text-[#111827]">{comparisonResult.conventional.metrics.ssim_formatted}</td>
                        <td className="py-2.5 px-4 font-mono font-bold text-[#0F766E]">{comparisonResult.adaptive.metrics.ssim_formatted}</td>
                        <td className="py-2.5 px-4 text-[#64748B]">Structural preservation of edges and gradients</td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-4 font-medium text-[#111827]">MSE (Mean Squared Error)</td>
                        <td className="py-2.5 px-4 font-mono text-[#64748B]">0.00000</td>
                        <td className="py-2.5 px-4 font-mono text-[#111827]">{comparisonResult.conventional.metrics.mse_formatted}</td>
                        <td className="py-2.5 px-4 font-mono font-bold text-[#0F766E]">{comparisonResult.adaptive.metrics.mse_formatted}</td>
                        <td className="py-2.5 px-4 text-[#64748B]">Lower error variance</td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-4 font-medium text-[#111827]">Bits Per Pixel (BPP)</td>
                        <td className="py-2.5 px-4 font-mono text-[#64748B]">0.00000 bpp</td>
                        <td className="py-2.5 px-4 font-mono text-[#111827]">{comparisonResult.conventional.metrics.bpp_formatted}</td>
                        <td className="py-2.5 px-4 font-mono text-[#0F766E]">{comparisonResult.adaptive.metrics.bpp_formatted}</td>
                        <td className="py-2.5 px-4 text-[#64748B]">Carrier utilization efficiency</td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-4 font-medium text-[#111827]">Altered Channels</td>
                        <td className="py-2.5 px-4 font-mono text-[#64748B]">0</td>
                        <td className="py-2.5 px-4 font-mono text-[#111827]">
                          {comparisonResult.conventional.metrics.altered_channels_count.toLocaleString()} ({comparisonResult.conventional.metrics.altered_channels_pct.toFixed(2)}%)
                        </td>
                        <td className="py-2.5 px-4 font-mono text-[#0F766E]">
                          {comparisonResult.adaptive.metrics.altered_channels_count.toLocaleString()} ({comparisonResult.adaptive.metrics.altered_channels_pct.toFixed(2)}%)
                        </td>
                        <td className="py-2.5 px-4 text-[#64748B]">Concealed exclusively in low-cost texture locations</td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-4 font-medium text-[#111827]">Embedding Latency (CPU)</td>
                        <td className="py-2.5 px-4 font-mono text-[#64748B]">N/A</td>
                        <td className="py-2.5 px-4 font-mono text-[#111827]">{comparisonResult.conventional.embedding_time_ms} ms</td>
                        <td className="py-2.5 px-4 font-mono text-[#0F766E]">{comparisonResult.adaptive.embedding_time_ms} ms</td>
                        <td className="py-2.5 px-4 text-[#64748B]">Includes CNN inference + Scrypt KDF on Intel CPU</td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-4 font-medium text-[#111827]">Payload Extraction Success</td>
                        <td className="py-2.5 px-4 font-mono text-[#64748B]">N/A</td>
                        <td className="py-2.5 px-4 text-emerald-700 font-semibold">
                          {comparisonResult.conventional.extraction_verified ? 'Verified (100%)' : 'Failed'}
                        </td>
                        <td className="py-2.5 px-4 text-emerald-700 font-semibold">
                          {comparisonResult.adaptive.extraction_verified ? 'Verified (100%)' : 'Failed'}
                        </td>
                        <td className="py-2.5 px-4 text-[#64748B]">Exact bit-for-bit message recovery verified</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </Card>

              {/* Research Insights Banner */}
              <div className="p-4 bg-[#F0FDFA] rounded-xl border border-[#CCFBF1] flex items-start gap-3">
                <Brain className="w-5 h-5 text-[#0F766E] shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <h4 className="text-xs font-bold text-[#0F766E]">
                    Scientific Findings & Analysis
                  </h4>
                  <p className="text-xs text-[#134E4A] leading-relaxed">
                    While conventional sequential 1-LSB spreads payload modifications blindly across smooth and textured areas alike,
                    AI Adaptive embedding prioritizes pixels with high texture complexity and edge variance. By confining modifications
                    away from flat regions, AI Adaptive embedding substantially impedes statistical steganalysis (such as RS and Chi-Square detection)
                    while maintaining verified 100% extraction recovery and high PSNR ({comparisonResult.adaptive.metrics.psnr_formatted}).
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ===================================================================== */}
      {/* TAB 2: PAIRWISE IMAGE EVALUATION (ORIGINAL FEATURE PRESERVED) */}
      {/* ===================================================================== */}
      {evaluationTab === 'pairwise' && (
        <div className="space-y-6">
          {pairwiseError && (
            <div className="p-4 bg-red-50 border border-red-200 rounded-xl flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
              <div>
                <h4 className="text-xs font-semibold text-red-950">Evaluation Error</h4>
                <p className="text-xs text-red-700 mt-0.5">{pairwiseError}</p>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <Card>
              <div className="px-5 py-3.5 border-b border-[#F1F5F9] flex items-center justify-between">
                <span className="text-xs font-semibold text-[#111827]">1. Original Cover Image</span>
                {coverImage && (
                  <span className="text-[11px] font-mono text-[#64748B]">
                    {coverImage.width} × {coverImage.height} px • {formatFileSize(coverImage.sizeBytes)}
                  </span>
                )}
              </div>
              <CardContent className="p-5">
                <UploadDropzone
                  onImageSelected={(img) => {
                    setCoverImage(img);
                    setMetricsResult(null);
                    setPairwiseError(null);
                  }}
                  selectedImage={coverImage}
                  title="Upload original cover"
                  subtitle="Select original carrier image prior to embedding"
                />
              </CardContent>
            </Card>

            <Card>
              <div className="px-5 py-3.5 border-b border-[#F1F5F9] flex items-center justify-between">
                <span className="text-xs font-semibold text-[#111827]">2. Stego Image (Concealed)</span>
                {stegoImage && (
                  <span className="text-[11px] font-mono text-[#0F766E]">
                    {stegoImage.width} × {stegoImage.height} px • {formatFileSize(stegoImage.sizeBytes)}
                  </span>
                )}
              </div>
              <CardContent className="p-5">
                <UploadDropzone
                  onImageSelected={(img) => {
                    setStegoImage(img);
                    setMetricsResult(null);
                    setPairwiseError(null);
                  }}
                  selectedImage={stegoImage}
                  acceptedFormats="image/png"
                  title="Upload stego image"
                  subtitle="Select generated PNG containing payload"
                />
              </CardContent>
            </Card>
          </div>

          {coverImage && stegoImage && !metricsResult && (
            <div className="flex justify-center">
              <Button
                type="button"
                variant="primary"
                size="lg"
                onClick={handleComputePairwise}
                isLoading={isComputingPair}
                leftIcon={<BarChart2 className="w-4 h-4" />}
              >
                Compute Empirical Distortion Metrics
              </Button>
            </div>
          )}

          {metricsResult && (
            <div className="space-y-6">
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3.5">
                <MetricCard
                  label="PSNR"
                  value={metricsResult.metrics.psnr_formatted}
                  subtext={metricsResult.metrics.psnr > 50 ? '> 50 dB imperceptible' : 'Measurable noise'}
                  accent="teal"
                />
                <MetricCard
                  label="SSIM"
                  value={metricsResult.metrics.ssim_formatted}
                  subtext="Max: 1.0 (Identical)"
                  accent="blue"
                />
                <MetricCard
                  label="MSE"
                  value={metricsResult.metrics.mse_formatted}
                  subtext="Mean squared error"
                />
                <MetricCard
                  label="Payload Size"
                  value={`${metricsResult.metrics.payload_bytes} Bytes`}
                  subtext={`${metricsResult.metrics.capacity_utilization_pct.toFixed(2)}% capacity`}
                />
                <MetricCard
                  label="Bits Per Pixel"
                  value={metricsResult.metrics.bpp_formatted}
                  subtext={`${metricsResult.metrics.altered_channels_pct.toFixed(2)}% modified`}
                />
              </div>

              {metricsResult.diff_image_base64 && (
                <Card className="overflow-hidden">
                  <div className="px-5 py-3.5 bg-[#F8FAFC] border-b border-[#E2E8F0] flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Layers className="w-4 h-4 text-[#0F766E]" />
                      <span className="text-xs font-semibold text-[#111827]">
                        Amplified LSB Spatial Difference Map (×120 Contrast)
                      </span>
                    </div>
                    <span className="text-[11px] font-mono text-[#64748B]">
                      Modified Channels: {metricsResult.metrics.altered_channels_count.toLocaleString()} (
                      {metricsResult.metrics.altered_channels_pct.toFixed(2)}%)
                    </span>
                  </div>
                  <CardContent className="p-5 flex flex-col items-center">
                    <img
                      src={metricsResult.diff_image_base64}
                      alt="Difference Map"
                      className="max-h-[300px] w-auto max-w-full object-contain rounded-lg border border-[#E2E8F0] bg-black"
                    />
                  </CardContent>
                </Card>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
