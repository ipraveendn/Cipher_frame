import React, { useState } from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { UploadDropzone } from '../components/ui/UploadDropzone';
import { PasswordInput } from '../components/ui/PasswordInput';
import { EmptyState } from '../components/ui/EmptyState';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useToast } from '../context/ToastContext';
import { api, ApiError } from '../services/api';
import type { UploadedImageDetails, ExtractResponse } from '../types';
import {
  KeyRound,
  FileText,
  ShieldCheck,
  Copy,
  Check,
  AlertCircle,
  RotateCcw,
  Brain,
} from 'lucide-react';

export const ExtractMessagePage: React.FC = () => {
  const { showToast } = useToast();

  const [stegoImage, setStegoImage] = useState<UploadedImageDetails | null>(null);
  const [passphrase, setPassphrase] = useState('');
  const [isExtracting, setIsExtracting] = useState(false);
  const [extractionResult, setExtractionResult] = useState<ExtractResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [errors, setErrors] = useState<{ [key: string]: string }>({});

  const handleExtract = async (e: React.FormEvent) => {
    e.preventDefault();

    const errs: { [key: string]: string } = {};
    if (!stegoImage) {
      errs.stegoImage = 'Please upload a stego PNG image.';
    }
    if (!passphrase) {
      errs.passphrase = 'Decryption passphrase is required.';
    }

    if (Object.keys(errs).length > 0 || !stegoImage) {
      setErrors(errs);
      return;
    }

    setIsExtracting(true);
    setErrors({});
    setErrorMessage(null);
    setExtractionResult(null);

    try {
      const result = await api.extractMessage(stegoImage.file, passphrase);
      setExtractionResult(result);
      showToast({
        type: 'success',
        title: 'Authentication Successful',
        message: 'GCM authentication tag verified. Secret message recovered with 100% fidelity.',
        duration: 5000,
      });
    } catch (err: unknown) {
      const message =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
          ? err.message
          : 'Extraction and decryption failed.';

      setErrorMessage(message);
      showToast({
        type: 'error',
        title: 'Extraction Failed',
        message,
        duration: 6000,
      });
    } finally {
      setIsExtracting(false);
    }
  };

  const handleCopy = () => {
    if (!extractionResult) return;
    navigator.clipboard.writeText(extractionResult.plaintext_message);
    setCopied(true);
    showToast({
      type: 'info',
      title: 'Copied to Clipboard',
      message: 'Plaintext message copied.',
      duration: 2500,
    });
    setTimeout(() => setCopied(false), 2000);
  };

  const handleReset = () => {
    setStegoImage(null);
    setPassphrase('');
    setExtractionResult(null);
    setErrorMessage(null);
    setErrors({});
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      <PageHeader
        title="Extract a Message"
        description="Load a previously generated stego image and authenticate its encrypted payload for message recovery."
        badge={<StatusBadge variant="teal">AES-GCM Authenticated Decryption</StatusBadge>}
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Stego Upload & Passphrase (6 cols) */}
        <div className="lg:col-span-6 space-y-6">
          <form onSubmit={handleExtract} className="space-y-6">
            <Card>
              <CardContent className="p-5 sm:p-6 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <label className="text-xs font-semibold text-[#111827]">
                      1. Stego Image Carrier
                    </label>
                    <p className="text-xs text-[#64748B]">
                      Upload the lossless PNG file containing the encrypted payload.
                    </p>
                  </div>
                  {stegoImage && (
                    <span className="text-[11px] font-mono text-[#0F766E] bg-[#F0FDFA] px-2 py-0.5 rounded border border-[#CCFBF1]">
                      {stegoImage.width} × {stegoImage.height} px
                    </span>
                  )}
                </div>

                <UploadDropzone
                  onImageSelected={(img) => {
                    setStegoImage(img);
                    setExtractionResult(null);
                    setErrorMessage(null);
                    if (img) setErrors((prev) => ({ ...prev, stegoImage: '' }));
                  }}
                  selectedImage={stegoImage}
                  acceptedFormats="image/png"
                  title="Upload stego image"
                  subtitle="Lossless PNG format only"
                />
                {errors.stegoImage && (
                  <p className="text-xs text-red-600">{errors.stegoImage}</p>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardContent className="p-5 sm:p-6 space-y-3">
                <div>
                  <label className="text-xs font-semibold text-[#111827]">
                    2. Decryption Passphrase
                  </label>
                  <p className="text-xs text-[#64748B] mt-0.5">
                    Enter the passphrase specified during concealment.
                  </p>
                </div>

                <PasswordInput
                  placeholder="Enter decryption passphrase"
                  value={passphrase}
                  onChange={(e) => {
                    setPassphrase(e.target.value);
                    if (errors.passphrase) setErrors((prev) => ({ ...prev, passphrase: '' }));
                  }}
                  error={errors.passphrase}
                  helperText="Required for Scrypt KDF key derivation and AES-256-GCM authentication tag check."
                />
              </CardContent>
            </Card>

            <div className="flex items-center gap-3">
              <Button
                type="submit"
                variant="primary"
                size="lg"
                isLoading={isExtracting}
                leftIcon={<KeyRound className="w-4 h-4" />}
                className="w-full sm:w-auto"
                disabled={isExtracting}
              >
                Extract Message
              </Button>
              {(extractionResult || errorMessage) && (
                <Button
                  type="button"
                  variant="outline"
                  size="lg"
                  onClick={handleReset}
                  leftIcon={<RotateCcw className="w-4 h-4" />}
                >
                  Clear
                </Button>
              )}
            </div>
          </form>
        </div>

        {/* Right Column: Extraction Results & Dynamic State (6 cols) */}
        <div className="lg:col-span-6 space-y-4">
          <Card>
            <CardContent className="p-6">
              {/* Idle State: No operation performed yet */}
              {!extractionResult && !errorMessage && !isExtracting && (
                <EmptyState
                  icon={<FileText className="w-5 h-5 text-[#94A3B8]" />}
                  title="Your recovered message will appear here."
                  description="Upload a valid stego PNG and supply the correct passphrase to initiate authenticated payload extraction."
                />
              )}

              {/* In-Flight State */}
              {isExtracting && (
                <div className="py-12 text-center space-y-3">
                  <div className="w-8 h-8 border-2 border-[#0F766E] border-t-transparent rounded-full animate-spin mx-auto" />
                  <p className="text-xs text-[#64748B]">
                    Reading 1-LSBs, verifying AISTEG header and computing AES-256-GCM authentication tag...
                  </p>
                </div>
              )}

              {/* Success State: Authenticated Decryption Result */}
              {extractionResult && (
                <div className="space-y-4 animate-in fade-in duration-300">
                  {/* Verified Header & Detected Algorithm Badge */}
                  <div className="flex items-center justify-between p-3 bg-emerald-50 border border-emerald-200 rounded-lg">
                    <div className="flex items-center gap-2">
                      <ShieldCheck className="w-4 h-4 text-emerald-600" />
                      <span className="text-xs font-semibold text-emerald-900">
                        Authentication Verified • Tag Validated
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <span className="text-[10px] font-mono text-emerald-700 bg-emerald-100/60 px-2 py-0.5 rounded">
                        AES-256-GCM
                      </span>
                      {extractionResult.is_adaptive ? (
                        <StatusBadge variant="teal" size="sm">
                          AI-Adaptive LSB
                        </StatusBadge>
                      ) : (
                        <StatusBadge variant="blue" size="sm">
                          Conventional LSB
                        </StatusBadge>
                      )}
                    </div>
                  </div>

                  {/* Recovered Plaintext Box */}
                  <div>
                    <div className="flex items-center justify-between mb-1.5">
                      <label className="text-xs font-semibold text-[#111827]">
                        Decrypted Plaintext
                      </label>
                      <button
                        type="button"
                        onClick={handleCopy}
                        className="inline-flex items-center gap-1 text-[11px] text-[#0F766E] hover:text-[#0D655E] font-medium"
                      >
                        {copied ? <Check className="w-3 h-3 text-emerald-600" /> : <Copy className="w-3 h-3" />}
                        <span>{copied ? 'Copied' : 'Copy Text'}</span>
                      </button>
                    </div>
                    <div className="p-3.5 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg text-sm text-[#111827] font-mono leading-relaxed select-all whitespace-pre-wrap break-words">
                      {extractionResult.plaintext_message}
                    </div>
                  </div>

                  {/* Extracted Payload Telemetry */}
                  <div className="p-3 bg-white border border-[#E2E8F0] rounded-lg text-xs space-y-1.5">
                    <div className="flex justify-between text-[#64748B]">
                      <span>Steganography Mode:</span>
                      <span className="font-semibold text-[#0F766E] flex items-center gap-1">
                        {extractionResult.is_adaptive ? (
                          <>
                            <Brain className="w-3.5 h-3.5 text-[#0F766E]" />
                            <span>AI-Guided Adaptive 1-LSB (Milestone 2)</span>
                          </>
                        ) : (
                          <span>Conventional Sequential 1-LSB (Milestone 1)</span>
                        )}
                      </span>
                    </div>
                    <div className="flex justify-between text-[#64748B]">
                      <span>Protocol Version & Marker:</span>
                      <span className="font-semibold text-[#111827]">v{extractionResult.version} (AISTEG 40B Header)</span>
                    </div>
                    <div className="flex justify-between text-[#64748B]">
                      <span>Ciphertext Length:</span>
                      <span className="font-semibold text-[#111827]">
                        {extractionResult.ciphertext_bytes} bytes (16B GCM tag)
                      </span>
                    </div>
                    <div className="flex justify-between text-[#64748B]">
                      <span>Total Payload Size:</span>
                      <span className="font-semibold text-[#111827]">
                        {extractionResult.total_payload_bytes} bytes
                      </span>
                    </div>
                    <div className="flex justify-between text-[#64748B]">
                      <span>Extraction Integrity:</span>
                      <span className="font-semibold text-emerald-700">100% Bit-Exact Match</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Failure State */}
              {errorMessage && (
                <div className="p-5 rounded-xl bg-red-50 border border-red-200 space-y-3 animate-in fade-in duration-300">
                  <div className="flex items-start gap-3">
                    <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                    <div>
                      <h4 className="text-sm font-semibold text-red-950">
                        Extraction / Authentication Failed
                      </h4>
                      <p className="text-xs text-red-700 mt-1 leading-relaxed">
                        {errorMessage}
                      </p>
                      <div className="mt-3 p-2.5 bg-white/70 rounded-md border border-red-200 text-[11px] text-red-800 space-y-1">
                        <div className="font-medium">Troubleshooting check:</div>
                        <ul className="list-disc pl-4 space-y-0.5">
                          <li>Ensure the passphrase matches the one used during embedding.</li>
                          <li>Confirm that the image was not compressed to JPEG or converted to lossy format.</li>
                          <li>Ensure the image was generated by CipherFrame.</li>
                        </ul>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
};
