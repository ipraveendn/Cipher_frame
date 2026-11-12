export type NavigationTab = 'overview' | 'hide' | 'extract' | 'analysis' | 'quality' | 'security' | 'about';

export type EmbeddingMode = 'standard' | 'adaptive';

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
  algorithm_mode?: string;
  model_version?: string;
  weights_loaded?: boolean;
  embedding_time_ms?: number;
  altered_channels?: number;
  metrics: ApiMetrics;
  capacity: CapacityInfo;
  stego_image_base64: string;
  stego_filename: string;
  stego_size_bytes: number;
  final_cost_map_base64?: string;
  cnn_cost_map_base64?: string;
  selected_overlay_base64?: string;
}

export interface ExtractResponse {
  success: boolean;
  plaintext_message: string;
  version: number;
  flags: number;
  is_adaptive?: boolean;
  algorithm_mode?: string;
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

export interface RegionStatistics {
  smooth_pct: number;
  medium_pct: number;
  high_pct: number;
  edge_pct: number;
  texture_pct: number;
}

export interface AnalysisResponse {
  success: boolean;
  width: number;
  height: number;
  analysis_time_ms: number;
  statistics: RegionStatistics;
  mean_complexity: number;
  std_complexity: number;
  max_complexity: number;
  min_complexity: number;
  complexity_map_base64: string;
  edge_map_base64: string;
  texture_map_base64: string;
  variance_map_base64: string;
  entropy_map_base64: string;
}

export interface CostMapResponse {
  success: boolean;
  model_version: string;
  weights_loaded: boolean;
  inference_time_ms: number;
  total_pixels: number;
  selected_pixels: number;
  selection_ratio: number;
  mean_cost: number;
  std_cost: number;
  final_cost_map_base64: string;
  cnn_cost_map_base64: string;
  selected_overlay_base64: string;
}

export interface ModelInfoResponse {
  status: string;
  model_version: string;
  architecture: string;
  description: string;
  parameters: number;
  device: string;
  weights_loaded: boolean;
  training_metrics?: {
    best_epoch: number;
    best_val_loss: number;
    final_train_loss: number;
    epochs_trained: number;
    num_train_patches: number;
    num_val_patches: number;
    num_test_patches: number;
  };
}

export interface MethodComparisonResult {
  method: string;
  metrics: ApiMetrics;
  embedding_time_ms: number;
  stego_image_base64: string;
  cost_map_base64?: string;
  selected_overlay_base64?: string;
  extraction_verified: boolean;
}

export interface ComparisonResponse {
  success: boolean;
  message_length_chars: number;
  payload_bytes: number;
  conventional: MethodComparisonResult;
  adaptive: MethodComparisonResult;
  comparison_summary: {
    psnr_difference_db: number;
    ssim_difference: number;
    conventional_psnr: string;
    adaptive_psnr: string;
    conventional_ssim: string;
    adaptive_ssim: string;
  };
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

// =====================================================================
// Milestone 3: Steganalysis Defense & Channel Robustness
// =====================================================================

export type ChannelDegradationType = 'jpeg' | 'gaussian_noise' | 'salt_pepper' | 'gaussian_blur';

export interface SecurityHardwareInfo {
  device: string;
  device_name: string;
  cuda_available: boolean;
  pytorch_version: string;
}

export interface SecurityModelCard {
  id: string;
  name: string;
  architecture: string;
  implemented: boolean;
  checkpoint_available: boolean;
  checkpoint_verified: boolean;
  is_trained: boolean;
  inference_available: boolean;
  compute_device: string;
  feature_dimension?: number;
  status_label: string;
  metadata?: any;
}

export interface SecurityModelsStatusResponse {
  success: boolean;
  hardware: SecurityHardwareInfo;
  models: {
    srm?: {
      available: boolean;
      feature_modes: string[];
      classifiers: string[];
      feature_dimensions: Record<string, number>;
    };
    xunet?: any;
    yedroudj_net?: any;
    srm_ridge?: SecurityModelCard;
    srm_fld?: SecurityModelCard;
    [key: string]: any;
  };
  model_cards?: Record<string, SecurityModelCard>;
}

export interface SteganalysisEvaluateResponse {
  success: boolean;
  model_name: string;
  prediction: 'cover' | 'stego';
  confidence: number;
  probabilities: {
    cover: number;
    stego: number;
  };
  inference_time_ms: number;
  checkpoint_metadata?: {
    created_at?: string;
    dataset_source?: string;
    [key: string]: any;
  };
}

export interface DeepLearningMetricsResponse {
  status: string;
  message?: string;
  configured_models?: string[];
  benchmarks?: Record<string, any>;
}

export interface RobustnessSimulationResponse {
  success: boolean;
  attack_type: string;
  parameter_name: string;
  parameter_value: number;
  carrier_ber: number;
  payload_ber: number;
  carrier_bits_altered: number;
  carrier_bits_total: number;
  payload_bits_altered: number;
  payload_bits_total: number;
  mse: number;
  psnr: number;
  ssim: number;
  extraction_success: boolean;
  tamper_detected: boolean;
  auth_status: string;
  decryption_status: string;
  plaintext_recovered?: string | null;
  degraded_image_base64: string;
  latency_ms: number;
}

export interface DatasetInfo {
  name: string;
  available: boolean;
  path: string;
  image_count: number;
  dimensions: string;
  generated_pairs_count: number;
  splits: {
    train: number;
    val: number;
    test: number;
  };
  status: string;
}

export interface DatasetsStatusResponse {
  success: boolean;
  datasets: {
    bossbase: DatasetInfo;
    bows2: DatasetInfo;
  };
  benchmark_status: string;
  last_successful_benchmark?: string | null;
  available_result_files: string[];
  benchmarks_summary?: any[];
}

