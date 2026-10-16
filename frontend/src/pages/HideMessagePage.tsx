import React, { useState } from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { UploadDropzone } from '../components/ui/UploadDropzone';
import { ImagePreview } from '../components/ui/ImagePreview';
import { TextArea } from '../components/ui/TextArea';
import { PasswordInput } from '../components/ui/PasswordInput';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useToast } from '../context/ToastContext';
import { api, ApiError } from '../services/api';
import type { UploadedImageDetails, EmbedResponse } from '../types';
import {
  Lock,
  ShieldAlert,
  AlertCircle,
  Download,
  CheckCircle2,
  RotateCcw,
  Sparkles,
} from 'lucide-react';

export const HideMessagePage: React.FC = () => {
  const { showToast } = useToast();

  const [coverImage, setCoverImage] = useState<UploadedImageDetails | null>(null);
  const [secretMessage, setSecretMessage] = useState('');
  const [passphrase, setPassphrase] = useState('');
  const [confirmPassphrase, setConfirmPassphrase] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errors, setErrors] = useState<{ [key: string]: string }>({});
  const [embedResult, setEmbedResult] = useState<EmbedResponse | null>(null);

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

  const handlePrepareStego = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!validateForm() || !coverImage) return;

    setIsSubmitting(true);
    setErrors({});

    try {
      const response = await api.embedMessage(
        coverImage.file,
        secretMessage,
        passphrase,
        confirmPassphrase
      );

      setEmbedResult(response);
      showToast({
        type: 'success',
        title: 'Concealment Complete',
        message: `Secret encrypted (AES-256-GCM) and embedded into 1-LSBs. PSNR: ${response.metrics.psnr_formatted}.`,
        duration: 5000,
      });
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
        description="Prepare an image carrier and a private message for authenticated encrypted concealment."
        badge={<StatusBadge variant="teal">AES-256-GCM + 1-LSB Active</StatusBadge>}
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
                      Upload standard RGB PNG or JPEG image.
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
                    if (img) setErrors((prev) => ({ ...prev, coverImage: '', form: '' }));
                  }}
                  selectedImage={coverImage}
                  title="Upload cover image"
                  subtitle="PNG or JPEG file up to 25 MB"
                />
                {errors.coverImage && (
                  <p className="text-xs text-red-600">{errors.coverImage}</p>
                )}
              </CardContent>
            </Card>

            {/* Step 2: Secret Message Text Area */}
            <Card>
              <CardContent className="p-5 sm:p-6 space-y-3">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-[#111827]">
                    2. Private Message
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
                  helperText="Plaintext will be authenticated and encrypted using AES-256-GCM prior to embedding."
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
                    The receiver will require the exact same passphrase for authenticated decryption. Never stored in the stego image or transmitted over the channel.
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
                Prepare Stego Image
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
            /* Successful Stego Result Card */
            <Card className="border-[#0F766E]/30 shadow-sm overflow-hidden animate-in fade-in duration-300">
              {/* Header Bar */}
              <div className="px-4 py-3 bg-[#F0FDFA] border-b border-[#CCFBF1] flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-[#0F766E]" />
                  <span className="text-xs font-bold text-[#0F766E]">
                    Stego Image Ready
                  </span>
                </div>
                <span className="text-[10px] font-mono text-[#0F766E] bg-white px-2 py-0.5 rounded border border-[#CCFBF1]">
                  {(embedResult.stego_size_bytes / 1024).toFixed(1)} KB PNG
                </span>
              </div>

              {/* Stego Image Display */}
              <div className="relative p-4 flex items-center justify-center bg-[#F8FAFC]/50 min-h-[240px]">
                <img
                  src={embedResult.stego_image_base64}
                  alt="Generated Stego Carrier"
                  className="max-h-[280px] w-auto max-w-full object-contain rounded-lg border border-[#E2E8F0] shadow-2xs"
                />
              </div>

              {/* Action: Download PNG */}
              <div className="p-4 bg-white border-t border-[#F1F5F9] space-y-3">
                <Button
                  type="button"
                  variant="primary"
                  size="md"
                  onClick={handleDownload}
                  leftIcon={<Download className="w-4 h-4" />}
                  className="w-full justify-center"
                >
                  Download Stego Image (PNG)
                </Button>

                {/* Empirical Quality Telemetry */}
                <div className="pt-2">
                  <div className="text-[11px] font-semibold text-[#111827] mb-2 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-[#0F766E]" />
                    <span>Empirical Quality Metrics:</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-center">
                    <div className="p-2 bg-[#F8FAFC] rounded-lg border border-[#E2E8F0]">
                      <div className="text-[10px] uppercase text-[#64748B] font-semibold">PSNR</div>
                      <div className="text-xs font-bold text-[#0F766E] mt-0.5">
                        {embedResult.metrics.psnr_formatted}
                      </div>
                    </div>
                    <div className="p-2 bg-[#F8FAFC] rounded-lg border border-[#E2E8F0]">
                      <div className="text-[10px] uppercase text-[#64748B] font-semibold">SSIM</div>
                      <div className="text-xs font-bold text-[#2563EB] mt-0.5">
                        {embedResult.metrics.ssim_formatted}
                      </div>
                    </div>
                    <div className="p-2 bg-[#F8FAFC] rounded-lg border border-[#E2E8F0]">
                      <div className="text-[10px] uppercase text-[#64748B] font-semibold">MSE</div>
                      <div className="text-xs font-bold text-[#111827] mt-0.5">
                        {embedResult.metrics.mse_formatted}
                      </div>
                    </div>
                    <div className="p-2 bg-[#F8FAFC] rounded-lg border border-[#E2E8F0]">
                      <div className="text-[10px] uppercase text-[#64748B] font-semibold">Payload Density</div>
                      <div className="text-xs font-bold text-[#111827] mt-0.5">
                        {embedResult.metrics.bpp_formatted}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="p-2.5 rounded-lg bg-[#F0FDFA] border border-[#CCFBF1] text-[11px] text-[#134E4A] leading-relaxed">
                  Lossless PNG format guarantees zero degradation of 1-LSB bits. You can now switch to <b>Extract Message</b> to verify recovery.
                </div>
              </div>
            </Card>
          ) : (
            /* Unmodified Cover Preview */
            <ImagePreview
              image={coverImage}
              captionTitle="Cover Carrier"
              captionText="Standard 24-bit RGB pixel stream used for reversible 1-LSB spatial insertion."
            />
          )}
        </div>
      </div>
    </div>
  );
};
