import React, { useState } from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { UploadDropzone } from '../components/ui/UploadDropzone';
import { TextArea } from '../components/ui/TextArea';
import { PasswordInput } from '../components/ui/PasswordInput';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useToast } from '../context/ToastContext';
import { api, ApiError } from '../services/api';
import type { UploadedImageDetails, EmbedResponse, CostMapResponse, EmbeddingMode } from '../types';
import {
  Lock,
  ShieldAlert,
  AlertCircle,
  Download,
  CheckCircle2,
  RotateCcw,
  Sparkles,
  Brain,
  Sliders,
  Layers,
  Activity,
  FileText,
} from 'lucide-react';

export const HideMessagePage: React.FC = () => {
  const { showToast } = useToast();

  const [embeddingMode, setEmbeddingMode] = useState<EmbeddingMode>('adaptive');
  const [coverImage, setCoverImage] = useState<UploadedImageDetails | null>(null);
  const [secretMessage, setSecretMessage] = useState('');
  const [passphrase, setPassphrase] = useState('');
  const [confirmPassphrase, setConfirmPassphrase] = useState('');
  const [alphaCnn, setAlphaCnn] = useState<number>(0.65);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isLoadingPreview, setIsLoadingPreview] = useState(false);
  const [errors, setErrors] = useState<{ [key: string]: string }>({});
  const [embedResult, setEmbedResult] = useState<EmbedResponse | null>(null);
  const [costMapPreview, setCostMapPreview] = useState<CostMapResponse | null>(null);

  const validateForm = (): boolean => {
    const errs: { [key: string]: string } = {};

    if (!coverImage) {
      errs.coverImage = 'Please select a cover image.';
    }
    if (!secretMessage.trim()) {
      errs.secretMessage = 'Private message cannot be empty.';
    }
    if (!passphrase) {
      errs.passphrase = 'Passphrase is required.';
    } else if (passphrase.length < 6) {
      errs.passphrase = 'Passphrase must be at least 6 characters.';
    }
    if (passphrase !== confirmPassphrase) {
      errs.confirmPassphrase = 'Passphrase and confirmation do not match.';
    }

    setErrors(errs);
    return Object.keys(errs).length === 0;
  };

  const handleFetchPreview = async () => {
    if (!coverImage) return;
    setIsLoadingPreview(true);
    try {
      const data = await api.getCostMapPreview(coverImage.file, alphaCnn, 0.35);
      setCostMapPreview(data);
      showToast({
        type: 'info',
        title: 'Cost Map Preview Ready',
        message: `Neural distortion cost computed in ${data.inference_time_ms} ms.`,
        duration: 3500,
      });
    } catch (err: unknown) {
      const msg = err instanceof ApiError ? err.message : 'Could not generate cost map preview.';
      showToast({ type: 'warning', title: 'Preview Unavailable', message: msg, duration: 4000 });
    } finally {
      setIsLoadingPreview(false);
    }
  };

  const handlePrepareStego = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!validateForm() || !coverImage) return;

    setIsSubmitting(true);
    setErrors({});

    try {
      let response: EmbedResponse;
      if (embeddingMode === 'adaptive') {
        response = await api.embedAdaptiveMessage(
          coverImage.file,
          secretMessage,
          passphrase,
          confirmPassphrase,
          alphaCnn
        );
        showToast({
          type: 'success',
          title: 'AI Adaptive Concealment Complete',
          message: `Secret encrypted (AES-256-GCM) and placed in low-distortion pixels. PSNR: ${response.metrics.psnr_formatted}.`,
          duration: 5000,
        });
      } else {
        response = await api.embedMessage(
          coverImage.file,
          secretMessage,
          passphrase,
          confirmPassphrase
        );
        showToast({
          type: 'success',
          title: 'Concealment Complete',
          message: `Secret encrypted (AES-256-GCM) and embedded into sequential 1-LSBs. PSNR: ${response.metrics.psnr_formatted}.`,
          duration: 5000,
        });
      }

      setEmbedResult(response);
    } catch (err: unknown) {
      const message =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
          ? err.message
          : 'Failed to process stego embedding.';

      setErrors({ form: message });
      showToast({
        type: 'error',
        title: 'Embedding Failed',
        message,
        duration: 6000,
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDownload = () => {
    if (!embedResult) return;
    const link = document.createElement('a');
    link.href = embedResult.stego_image_base64;
    link.download = embedResult.stego_filename || 'cipherframe_stego.png';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    showToast({
      type: 'info',
      title: 'Download Started',
      message: 'Saved lossless PNG stego carrier to your device.',
      duration: 3000,
    });
  };

  const handleReset = () => {
    setEmbedResult(null);
    setCostMapPreview(null);
    setSecretMessage('');
    setPassphrase('');
    setConfirmPassphrase('');
    setErrors({});
  };

  // Estimate capacity on client for real-time guidance
  const payloadBytes = secretMessage ? new TextEncoder().encode(secretMessage).length : 0;
  const maxCarrierBytes = coverImage
    ? Math.floor((coverImage.width * coverImage.height * 3) / 8)
    : 0;
  const capacityUsedPct =
    maxCarrierBytes > 0 ? ((payloadBytes + 56) / maxCarrierBytes) * 100 : 0;

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      <PageHeader
        title="Hide a Message"
        description="Conceal confidential information with AES-256-GCM authenticated encryption and AI-guided adaptive image embedding."
        badge={
          <StatusBadge variant="teal">
            {embeddingMode === 'adaptive' ? 'AI-Adaptive Mode Active' : 'Sequential 1-LSB Active'}
          </StatusBadge>
        }
      />

      {errors.form && (
        <div className="p-4 bg-red-50 border border-red-200 rounded-xl flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
          <div>
            <h4 className="text-xs font-semibold text-red-950">Error Processing Carrier</h4>
            <p className="text-xs text-red-700 mt-0.5">{errors.form}</p>
          </div>
        </div>
      )}

      {/* Embedding Mode Selector Card */}
      <Card className="border-[#CCFBF1] bg-white">
        <CardContent className="p-4 sm:p-5">
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
            <div>
              <span className="text-xs font-bold text-[#111827] uppercase tracking-wider">
                Select Steganographic Embedding Engine
              </span>
              <p className="text-xs text-[#64748B] mt-0.5">
                Choose between standard sequential LSB or AI-guided adaptive embedding based on neural distortion cost maps.
              </p>
            </div>

            <div className="flex items-center gap-2 p-1 bg-[#F1F5F9] rounded-lg shrink-0">
              <button
                type="button"
                onClick={() => setEmbeddingMode('adaptive')}
                className={`flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-semibold transition-all ${
                  embeddingMode === 'adaptive'
                    ? 'bg-[#0F766E] text-white shadow-sm'
                    : 'text-[#475569] hover:text-[#111827]'
                }`}
              >
                <Brain className="w-3.5 h-3.5" />
                <span>AI Adaptive LSB</span>
                <span className="text-[10px] px-1.5 py-0.2 rounded bg-white/20">Rec</span>
              </button>

              <button
                type="button"
                onClick={() => setEmbeddingMode('standard')}
                className={`flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-semibold transition-all ${
                  embeddingMode === 'standard'
                    ? 'bg-[#0F766E] text-white shadow-sm'
                    : 'text-[#475569] hover:text-[#111827]'
                }`}
              >
                <FileText className="w-3.5 h-3.5" />
                <span>Standard 1-LSB</span>
              </button>
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Input Form (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          <form onSubmit={handlePrepareStego} className="space-y-6">
            {/* Step 1: Cover Image Upload */}
            <Card>
              <CardContent className="p-5 sm:p-6 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <label className="text-xs font-semibold text-[#111827]">
                      1. Cover Image Carrier
                    </label>
                    <p className="text-xs text-[#64748B]">
                      Upload standard RGB PNG, JPEG or WEBP image.
                    </p>
                  </div>
                  {coverImage && (
                    <span className="text-[11px] font-mono text-[#0F766E] bg-[#F0FDFA] px-2 py-0.5 rounded border border-[#CCFBF1]">
                      {coverImage.width} × {coverImage.height} px
                    </span>
                  )}
                </div>

                <UploadDropzone
                  onImageSelected={(img) => {
                    setCoverImage(img);
                    setEmbedResult(null);
                    setCostMapPreview(null);
                    if (img) setErrors((prev) => ({ ...prev, coverImage: '', form: '' }));
                  }}
                  selectedImage={coverImage}
                  title="Upload cover image"
                  subtitle="PNG, JPEG, or WEBP file up to 25 MB"
                />
                {errors.coverImage && (
                  <p className="text-xs text-red-600">{errors.coverImage}</p>
                )}

                {/* AI Adaptive Preview Controller */}
                {coverImage && embeddingMode === 'adaptive' && (
                  <div className="pt-2 border-t border-[#F1F5F9] space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-[#64748B] flex items-center gap-1">
                        <Sliders className="w-3.5 h-3.5 text-[#0F766E]" />
                        <span>CNN Distortion Weight (α = {alphaCnn.toFixed(2)})</span>
                      </span>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={handleFetchPreview}
                        disabled={isLoadingPreview}
                      >
                        {isLoadingPreview ? (
                          <>
                            <Activity className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                            Generating Cost Map...
                          </>
                        ) : (
                          <>
                            <Sparkles className="w-3.5 h-3.5 mr-1.5 text-[#0F766E]" />
                            Preview AI Cost Map
                          </>
                        )}
                      </Button>
                    </div>
                    <input
                      type="range"
                      min="0.1"
                      max="0.9"
                      step="0.05"
                      value={alphaCnn}
                      onChange={(e) => setAlphaCnn(parseFloat(e.target.value))}
                      className="w-full accent-[#0F766E] cursor-pointer"
                    />
                  </div>
                )}
              </CardContent>
            </Card>

            {/* AI Cost Map Preview Drawer (If fetched) */}
            {costMapPreview && embeddingMode === 'adaptive' && (
              <Card className="border-[#99F6E4] bg-[#F0FDFA]">
                <CardContent className="p-4 sm:p-5 space-y-3">
                  <div className="flex items-center justify-between">
                    <h4 className="text-xs font-bold text-[#0F766E] flex items-center gap-2">
                      <Layers className="w-4 h-4" />
                      AI Embedding Cost Map & Region Selection Preview
                    </h4>
                    <span className="text-[11px] font-mono text-[#0F766E]">
                      {costMapPreview.inference_time_ms} ms latency
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3 pt-1">
                    <div>
                      <span className="text-[10px] font-semibold text-[#134E4A] block mb-1">
                        Distortion Cost Heatmap (Jet)
                      </span>
                      <img
                        src={costMapPreview.final_cost_map_base64}
                        alt="Distortion Cost Map"
                        className="rounded border border-[#99F6E4] max-h-[140px] w-full object-contain bg-white"
                      />
                    </div>
                    <div>
                      <span className="text-[10px] font-semibold text-[#134E4A] block mb-1">
                        Selected Region Mask (Teal)
                      </span>
                      <img
                        src={costMapPreview.selected_overlay_base64}
                        alt="Selected Mask Overlay"
                        className="rounded border border-[#99F6E4] max-h-[140px] w-full object-contain bg-white"
                      />
                    </div>
                  </div>
                  <p className="text-[11px] text-[#134E4A]">
                    Blue areas represent lowest predicted distortion where bits will be safely concealed without disturbing smooth areas.
                  </p>
                </CardContent>
              </Card>
            )}

            {/* Step 2: Secret Message Text Area */}
            <Card>
              <CardContent className="p-5 sm:p-6 space-y-3">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-[#111827]">
                    2. Private Secret Message
                  </label>
                  {coverImage && payloadBytes > 0 && (
                    <span
                      className={`text-[11px] font-mono ${
                        capacityUsedPct > 100 ? 'text-red-600 font-bold' : 'text-[#64748B]'
                      }`}
                    >
                      {payloadBytes.toLocaleString()} B ({capacityUsedPct.toFixed(2)}% capacity)
                    </span>
                  )}
                </div>

                <TextArea
                  value={secretMessage}
                  onChange={(e) => {
                    setSecretMessage(e.target.value);
                    if (errors.secretMessage) setErrors((prev) => ({ ...prev, secretMessage: '', form: '' }));
                  }}
                  placeholder="Enter confidential text, coordinates, credentials, or private telemetry data..."
                  rows={4}
                  error={errors.secretMessage}
                  helperText="Plaintext is authenticated and encrypted with AES-256-GCM prior to embedding."
                />

                {capacityUsedPct > 100 && (
                  <div className="p-3 bg-red-50 border border-red-200 rounded-lg flex items-center gap-2 text-xs text-red-700">
                    <AlertCircle className="w-4 h-4 flex-shrink-0" />
                    <span>Message size exceeds the carrier capacity of the selected image.</span>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Step 3: Encryption Passphrase */}
            <Card>
              <CardContent className="p-5 sm:p-6 space-y-4">
                <div>
                  <label className="text-xs font-semibold text-[#111827]">
                    3. Encryption Passphrase
                  </label>
                  <p className="text-xs text-[#64748B] mt-0.5">
                    Used to derive a 256-bit AES key via Scrypt KDF with a unique 128-bit random salt.
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <PasswordInput
                    label="Passphrase"
                    placeholder="Min 6 characters"
                    value={passphrase}
                    onChange={(e) => {
                      setPassphrase(e.target.value);
                      if (errors.passphrase) setErrors((prev) => ({ ...prev, passphrase: '', form: '' }));
                    }}
                    error={errors.passphrase}
                  />
                  <PasswordInput
                    label="Confirm Passphrase"
                    placeholder="Re-enter passphrase"
                    value={confirmPassphrase}
                    onChange={(e) => {
                      setConfirmPassphrase(e.target.value);
                      if (errors.confirmPassphrase) setErrors((prev) => ({ ...prev, confirmPassphrase: '', form: '' }));
                    }}
                    error={errors.confirmPassphrase}
                  />
                </div>

                <div className="p-3 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg flex items-start gap-2">
                  <ShieldAlert className="w-4 h-4 text-[#64748B] flex-shrink-0 mt-0.5" />
                  <p className="text-xs text-[#64748B] leading-relaxed">
                    The receiver will require this exact passphrase to authenticate and extract the payload. Never stored inside the image.
                  </p>
                </div>
              </CardContent>
            </Card>

            {/* Submit Action Button */}
            <div className="flex items-center gap-3">
              <Button
                type="submit"
                variant="primary"
                size="lg"
                isLoading={isSubmitting}
                leftIcon={<Lock className="w-4 h-4" />}
                className="w-full sm:w-auto"
                disabled={isSubmitting || capacityUsedPct > 100}
              >
                {isSubmitting ? (
                  embeddingMode === 'adaptive' ? 'AI Embedding in Progress...' : 'Embedding...'
                ) : (
                  embeddingMode === 'adaptive' ? 'Conceal Message (AI Adaptive)' : 'Conceal Message (1-LSB)'
                )}
              </Button>
              {embedResult && (
                <Button
                  type="button"
                  variant="outline"
                  size="lg"
                  onClick={handleReset}
                  leftIcon={<RotateCcw className="w-4 h-4" />}
                >
                  Reset Form
                </Button>
              )}
            </div>
          </form>
        </div>

        {/* Right Column: Dynamic Preview & Stego Result (5 cols) */}
        <div className="lg:col-span-5 sticky top-[92px] space-y-4">
          {embedResult ? (
            <div className="space-y-4 animate-in fade-in duration-300">
              <Card>
                <div className="p-4 border-b border-[#E2E8F0] bg-[#F0FDFA] flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-[#0F766E]" />
                    <span className="text-xs font-bold text-[#0F766E]">
                      {embedResult.algorithm_mode === 'AI_ADAPTIVE'
                        ? 'AI Adaptive Stego Generated'
                        : 'Conventional Stego Generated'}
                    </span>
                  </div>
                  <StatusBadge variant="teal" size="sm">
                    Lossless PNG
                  </StatusBadge>
                </div>

                <CardContent className="p-5 space-y-4">
                  {/* Stego Image Preview */}
                  <div className="border border-[#E2E8F0] rounded-lg p-2 bg-[#F8FAFC] flex justify-center">
                    <img
                      src={embedResult.stego_image_base64}
                      alt="Stego Result"
                      className="max-h-[220px] w-auto object-contain rounded"
                    />
                  </div>

                  {/* Empirical Quality Metrics */}
                  <div className="grid grid-cols-2 gap-3 pt-1">
                    <div className="p-2.5 rounded-lg border border-[#E2E8F0] bg-white">
                      <span className="text-[10px] text-[#64748B] block">PSNR Metric</span>
                      <span className="text-sm font-bold text-[#111827]">
                        {embedResult.metrics.psnr_formatted}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-lg border border-[#E2E8F0] bg-white">
                      <span className="text-[10px] text-[#64748B] block">SSIM Metric</span>
                      <span className="text-sm font-bold text-[#111827]">
                        {embedResult.metrics.ssim_formatted}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-lg border border-[#E2E8F0] bg-white">
                      <span className="text-[10px] text-[#64748B] block">MSE Distortion</span>
                      <span className="text-sm font-bold text-[#111827]">
                        {embedResult.metrics.mse_formatted}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-lg border border-[#E2E8F0] bg-white">
                      <span className="text-[10px] text-[#64748B] block">Capacity Utilization</span>
                      <span className="text-sm font-bold text-[#111827]">
                        {embedResult.metrics.capacity_utilization_pct.toFixed(2)}%
                      </span>
                    </div>
                  </div>

                  {/* Download Button */}
                  <Button
                    variant="primary"
                    size="md"
                    className="w-full"
                    onClick={handleDownload}
                    leftIcon={<Download className="w-4 h-4" />}
                  >
                    Download Stego PNG ({((embedResult.stego_size_bytes || 0) / 1024).toFixed(1)} KB)
                  </Button>
                </CardContent>
              </Card>
            </div>
          ) : (
            <Card className="p-6 text-center">
              <div className="py-8 space-y-3">
                <div className="w-12 h-12 rounded-full bg-[#F0FDFA] text-[#0F766E] flex items-center justify-center mx-auto">
                  <Brain className="w-6 h-6" />
                </div>
                <h3 className="text-sm font-bold text-[#111827]">Stego Carrier Preview</h3>
                <p className="text-xs text-[#64748B] max-w-xs mx-auto">
                  Upload an image and enter a secret message to generate the encrypted stego carrier.
                </p>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
