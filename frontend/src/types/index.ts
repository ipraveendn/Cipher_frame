export type NavigationTab = 'overview' | 'hide' | 'extract' | 'quality' | 'about';

export interface UploadedImageDetails {
  file: File;
  previewUrl: string;
  name: string;
  sizeBytes: number;
  width: number;
  height: number;
  format: string;
}

export interface ApiMetrics {
  mse: number;
  mse_formatted: string;
  psnr: number;
  psnr_formatted: string;
  ssim: number;
  ssim_formatted: string;
  payload_bytes: number;
  payload_bits: number;
  total_pixels: number;
  total_carrier_bits: number;
  bpp: number;
  bpp_formatted: string;
  capacity_utilization_pct: number;
  altered_channels_count: number;
  total_channels_count: number;
  altered_channels_pct: number;
}

export interface CapacityInfo {
  width: number;
  height: number;
  channels: number;
  total_pixels: number;
  total_carrier_bits: number;
  max_payload_bytes: number;
  header_bytes: number;
  crypto_overhead_bytes: number;
  max_message_bytes: number;
}

export interface EmbedResponse {
  success: boolean;
  metrics: ApiMetrics;
  capacity: CapacityInfo;
  stego_image_base64: string;
  stego_filename: string;
  stego_size_bytes: number;
}

export interface ExtractResponse {
  success: boolean;
  plaintext_message: string;
  version: number;
  flags: number;
  ciphertext_bytes: number;
  total_payload_bytes: number;
}

export interface MetricsResponse {
  success: boolean;
  metrics: ApiMetrics;
  cover_details: {
    width: number;
    height: number;
    size_bytes: number;
    format: string;
  };
  stego_details: {
    width: number;
    height: number;
    size_bytes: number;
    format: string;
  };
  diff_image_base64: string;
}

export interface ImageMetricsData {
  psnr: number | null;
  ssim: number | null;
  mse: number | null;
  payloadBytes: number;
  bpp: number;
  capacityUtilizationPct: number;
  calculated: boolean;
}

export type ToastType = 'info' | 'success' | 'warning' | 'error';

export interface ToastMessage {
  id: string;
  type: ToastType;
  title: string;
  message?: string;
  duration?: number;
}
