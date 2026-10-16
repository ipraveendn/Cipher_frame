import React, { useState } from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { MetricCard } from '../components/ui/MetricCard';
import { UploadDropzone } from '../components/ui/UploadDropzone';
import { StatusBadge } from '../components/ui/StatusBadge';
import { Button } from '../components/ui/Button';
import { useToast } from '../context/ToastContext';
import { api, ApiError } from '../services/api';
import type { UploadedImageDetails, MetricsResponse } from '../types';
import {
  ShieldAlert,
  BarChart2,
  AlertCircle,
  RotateCcw,
  Layers,
} from 'lucide-react';

export const ImageQualityPage: React.FC = () => {
  const { showToast } = useToast();

  const [coverImage, setCoverImage] = useState<UploadedImageDetails | null>(null);
  const [stegoImage, setStegoImage] = useState<UploadedImageDetails | null>(null);
  const [isComputing, setIsComputing] = useState(false);
  const [metricsResult, setMetricsResult] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  const handleCompute = async () => {
    if (!coverImage || !stegoImage) return;

    if (coverImage.width !== stegoImage.width || coverImage.height !== stegoImage.height) {
      const msg = `Image dimensions mismatch: Cover is ${coverImage.width}×${coverImage.height} px, but Stego is ${stegoImage.width}×${stegoImage.height} px.`;
      setError(msg);
      showToast({
        type: 'error',
        title: 'Dimension Mismatch',
        message: msg,
        duration: 5000,
      });
      return;
    }

    setIsComputing(true);
    setError(null);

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
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
          ? err.message
          : 'Failed to compute quality metrics.';

      setError(msg);
      showToast({
        type: 'error',
        title: 'Evaluation Failed',
        message: msg,
        duration: 5000,
      });
    } finally {
      setIsComputing(false);
    }
  };

  const handleReset = () => {
    setCoverImage(null);
    setStegoImage(null);
    setMetricsResult(null);
    setError(null);
  };

  const hasMetrics = metricsResult !== null;

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      <PageHeader
        title="Image Quality"
        description="Compute real empirical distortion measurements (MSE, PSNR, SSIM, BPP) between cover and stego carriers."
        badge={<StatusBadge variant="blue">Empirical Evaluation Suite</StatusBadge>}
        actions={
          (coverImage || stegoImage || hasMetrics) && (
            <Button
              variant="outline"
              size="sm"
              onClick={handleReset}
              leftIcon={<RotateCcw className="w-3.5 h-3.5" />}
            >
              Reset Pair
            </Button>
          )
        }
      />

      {error && (
        <div className="p-4 bg-red-50 border border-red-200 rounded-xl flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
          <div>
            <h4 className="text-xs font-semibold text-red-950">Evaluation Error</h4>
            <p className="text-xs text-red-700 mt-0.5">{error}</p>
          </div>
        </div>
      )}

      {/* Side-by-Side Image Comparison Layout */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Original Cover Container */}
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
                setError(null);
              }}
              selectedImage={coverImage}
              title="Upload original cover"
              subtitle="Select original carrier image prior to embedding"
            />
          </CardContent>
        </Card>

        {/* Stego Image Container */}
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
                setError(null);
              }}
              selectedImage={stegoImage}
              acceptedFormats="image/png"
              title="Upload stego image"
              subtitle="Select generated PNG containing payload"
            />
          </CardContent>
        </Card>
      </div>

      {/* Action to trigger real computation */}
      {coverImage && stegoImage && !hasMetrics && (
        <div className="flex justify-center">
          <Button
            type="button"
            variant="primary"
            size="lg"
            onClick={handleCompute}
            isLoading={isComputing}
            leftIcon={<BarChart2 className="w-4 h-4" />}
          >
            Compute Empirical Distortion Metrics
          </Button>
        </div>
      )}

      {/* Metrics Grid */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm font-semibold text-[#111827]">
            Empirical Quality Evaluation
          </h2>
          <span className="text-xs text-[#64748B]">
            {hasMetrics ? 'Empirical Measurements Active' : 'Upload both images to evaluate'}
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3.5">
          <MetricCard
            label="PSNR"
            value={hasMetrics ? metricsResult.metrics.psnr_formatted : '—'}
            subtext={hasMetrics ? (metricsResult.metrics.psnr > 50 ? '> 50 dB imperceptible' : 'Measurable noise') : 'Awaiting image pair'}
            tooltip="Peak Signal-to-Noise Ratio: logarithmic decibel measure of fidelity between cover and stego."
            accent={hasMetrics ? 'teal' : 'neutral'}
          />
          <MetricCard
            label="SSIM"
            value={hasMetrics ? metricsResult.metrics.ssim_formatted : '—'}
            subtext={hasMetrics ? 'Max: 1.0 (Identical)' : 'Awaiting image pair'}
            tooltip="Structural Similarity Index: evaluates luminance, contrast, and structural preservation."
            accent={hasMetrics ? 'blue' : 'neutral'}
          />
          <MetricCard
            label="MSE"
            value={hasMetrics ? metricsResult.metrics.mse_formatted : '—'}
            subtext={hasMetrics ? 'Mean squared error' : 'Awaiting image pair'}
            tooltip="Mean Squared Error: cumulative squared variance across all RGB channel bytes."
          />
          <MetricCard
            label="Payload Size"
            value={hasMetrics ? `${metricsResult.metrics.payload_bytes} Bytes` : '—'}
            subtext={hasMetrics ? `${metricsResult.metrics.capacity_utilization_pct.toFixed(2)}% capacity` : 'Awaiting image pair'}
            tooltip="Detected steganographic binary payload size including 40-byte AISTEG header."
          />
          <MetricCard
            label="Bits Per Pixel"
            value={hasMetrics ? metricsResult.metrics.bpp_formatted : '—'}
            subtext={hasMetrics ? `${metricsResult.metrics.altered_channels_pct.toFixed(2)}% channels modified` : 'Awaiting image pair'}
            tooltip="Spatial payload density: defined as (Payload Bits / Total Pixels)."
          />
        </div>
      </div>

      {/* Amplified Difference Visual Map */}
      {hasMetrics && metricsResult.diff_image_base64 && (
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
              alt="Amplified LSB Difference Map"
              className="max-h-[300px] w-auto max-w-full object-contain rounded-lg border border-[#E2E8F0] shadow-2xs bg-black"
            />
            <p className="text-xs text-[#64748B] mt-3 max-w-md text-center leading-relaxed">
              Unmodified 1-LSB changes are invisible to the naked eye ($|\Delta| \le 1$). This map amplifies channel differences by 120× to highlight spatial distribution of embedded bits.
            </p>
          </CardContent>
        </Card>
      )}

      {/* Scientific Research Note on Steganalysis */}
      <div className="p-4 bg-white rounded-xl border border-[#E2E8F0] shadow-2xs">
        <div className="flex items-start gap-3">
          <ShieldAlert className="w-4 h-4 text-[#0F766E] flex-shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="text-xs font-semibold text-[#111827]">
              Research Notice on Perceptual vs. Statistical Security
            </h4>
            <p className="text-xs text-[#64748B] leading-relaxed">
              While high PSNR (&gt; 50 dB) and SSIM (&gt; 0.999) confirm that spatial LSB modifications are imperceptible to the human eye, 
              uniform spatial embedding in smooth image regions creates detectable statistical anomalies against targeted steganalysis 
              (such as Chi-square and Sample Pair analysis). This limitation provides the scientific rationale for{' '}
              <b>Milestone 2: AI-Driven Adaptive Region Selection</b>, which uses deep learning feature maps to confine embedding exclusively to high-entropy edge textures.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
