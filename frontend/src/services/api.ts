/**
 * API Client Service for CipherFrame
 * Communicates with the FastAPI backend via Vite proxy (/api/*) in local development
 * or via VITE_API_BASE_URL in production hosting (e.g. Render).
 * Milestone 2: Adds AI adaptive steganography, complexity analysis, cost maps, and comparison.
 */

import type {
  EmbedResponse,
  ExtractResponse,
  MetricsResponse,
  AnalysisResponse,
  CostMapResponse,
  ModelInfoResponse,
  ComparisonResponse,
  SecurityModelsStatusResponse,
  SteganalysisEvaluateResponse,
  DeepLearningMetricsResponse,
  RobustnessSimulationResponse,
  DatasetsStatusResponse,
  ChannelDegradationType,
} from '../types';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

/**
 * Resolves API URL based on VITE_API_BASE_URL environment variable.
 * - In local development: defaults to relative `/api/...` which Vite proxies to http://127.0.0.1:8000
 * - In production hosting: uses VITE_API_BASE_URL (e.g., https://cipher-frame-backend.onrender.com)
 */
export function getApiUrl(path: string): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const rawBase =
    import.meta.env.VITE_API_BASE_URL ||
    (import.meta.env.PROD ? 'https://cipher-frame-backend.onrender.com' : '');

  if (!rawBase || typeof rawBase !== 'string' || rawBase.trim() === '') {
    return normalizedPath;
  }

  const cleanBase = rawBase.trim().replace(/\/+$/, '');
  if (cleanBase.endsWith('/api') && normalizedPath.startsWith('/api')) {
    return `${cleanBase}${normalizedPath.substring(4)}`;
  }
  return `${cleanBase}${normalizedPath}`;
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let errorMessage = `Request failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data && data.detail) {
        errorMessage = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // Body is not JSON
    }
    throw new ApiError(errorMessage, res.status);
  }
  return res.json() as Promise<T>;
}

async function safeFetch(path: string, init?: RequestInit): Promise<Response> {
  const url = getApiUrl(path);
  try {
    return await fetch(url, init);
  } catch (err: unknown) {
    const errorMsg =
      err instanceof Error ? err.message : typeof err === 'string' ? err : 'Network request failed';

    if (errorMsg.toLowerCase().includes('failed to fetch')) {
      throw new ApiError(
        `Unable to reach backend service at ${url}. Verify the backend server is running and accessible (or check CORS configuration).`,
        0
      );
    }
    throw new ApiError(errorMsg, 0);
  }
}

export const api = {
  /**
   * Confirms backend service health and module availability.
   */
  async checkHealth(): Promise<{ status: string; app: string; version: string; milestone: string }> {
    const res = await safeFetch('/api/health');
    return handleResponse(res);
  },

  /**
   * Encrypts plaintext message with AES-256-GCM and embeds it into cover image 1-LSBs (Conventional).
   */
  async embedMessage(
    coverFile: File,
    secretMessage: string,
    passphrase: string,
    confirmPassphrase?: string
  ): Promise<EmbedResponse> {
    const formData = new FormData();
    formData.append('cover_image', coverFile);
    formData.append('secret_message', secretMessage);
    formData.append('passphrase', passphrase);
    if (confirmPassphrase) {
      formData.append('confirm_passphrase', confirmPassphrase);
    }

    const res = await safeFetch('/api/embed', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<EmbedResponse>(res);
  },

  /**
   * AI-Guided Adaptive Steganography:
   * Analyzes spatial complexity, runs CNN distortion cost estimation, and embeds in low-distortion pixels.
   */
  async embedAdaptiveMessage(
    coverFile: File,
    secretMessage: string,
    passphrase: string,
    confirmPassphrase?: string,
    alphaCnn: number = 0.65
  ): Promise<EmbedResponse> {
    const formData = new FormData();
    formData.append('cover_image', coverFile);
    formData.append('secret_message', secretMessage);
    formData.append('passphrase', passphrase);
    if (confirmPassphrase) {
      formData.append('confirm_passphrase', confirmPassphrase);
    }
    formData.append('alpha_cnn', alphaCnn.toString());

    const res = await safeFetch('/api/adaptive/embed', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<EmbedResponse>(res);
  },

  /**
   * Universal extraction endpoint:
   * Auto-detects Conventional LSB vs AI-Adaptive LSB, reconstructs positions, and decrypts.
   */
  async extractMessage(stegoFile: File, passphrase: string): Promise<ExtractResponse> {
    const formData = new FormData();
    formData.append('stego_image', stegoFile);
    formData.append('passphrase', passphrase);

    const res = await safeFetch('/api/extract', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<ExtractResponse>(res);
  },

  /**
   * Computes scientific distortion metrics (MSE, PSNR, SSIM, BPP) between cover and stego images.
   */
  async computeMetrics(coverFile: File, stegoFile: File): Promise<MetricsResponse> {
    const formData = new FormData();
    formData.append('cover_image', coverFile);
    formData.append('stego_image', stegoFile);

    const res = await safeFetch('/api/metrics', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<MetricsResponse>(res);
  },

  /**
   * Computes spatial image complexity metrics and visual heatmaps.
   */
  async analyzeComplexity(imageFile: File, windowSize: number = 5): Promise<AnalysisResponse> {
    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('window_size', windowSize.toString());

    const res = await safeFetch('/api/adaptive/analyze', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<AnalysisResponse>(res);
  },

  /**
   * Generates AI distortion cost map and selected region overlay preview.
   */
  async getCostMapPreview(
    imageFile: File,
    alphaCnn: number = 0.65,
    targetCapacityRatio: number = 0.35
  ): Promise<CostMapResponse> {
    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('alpha_cnn', alphaCnn.toString());
    formData.append('target_capacity_ratio', targetCapacityRatio.toString());

    const res = await safeFetch('/api/adaptive/cost-map', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<CostMapResponse>(res);
  },

  /**
   * Retrieves AI CNN architecture metadata, version, and training status.
   */
  async getModelInfo(): Promise<ModelInfoResponse> {
    const res = await safeFetch('/api/adaptive/model-info');
    return handleResponse<ModelInfoResponse>(res);
  },

  /**
   * Runs side-by-side empirical comparison between Conventional 1-LSB and AI Adaptive 1-LSB.
   */
  async compareMethods(
    coverFile: File,
    secretMessage: string,
    passphrase: string
  ): Promise<ComparisonResponse> {
    const formData = new FormData();
    formData.append('cover_image', coverFile);
    formData.append('secret_message', secretMessage);
    formData.append('passphrase', passphrase);

    const res = await safeFetch('/api/compare', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<ComparisonResponse>(res);
  },

  // =====================================================================
  // Milestone 3: Steganalysis Defense & Robustness Endpoints
  // =====================================================================

  /**
   * Retrieves operational availability, implementation, and training status of defense models
   * (SRM Ridge, SRM FLD, Xu-Net, Yedroudj-Net).
   */
  async getSecurityModelsStatus(): Promise<SecurityModelsStatusResponse> {
    const res = await safeFetch('/api/security/models/status');
    return handleResponse<SecurityModelsStatusResponse>(res);
  },

  /**
   * Evaluates a stego or cover image against spatial steganalysis models.
   * Untrained models return HTTP 503 per academic integrity guardrails.
   */
  async evaluateSteganalysis(
    imageFile: File,
    modelName: string = 'xunet'
  ): Promise<SteganalysisEvaluateResponse> {
    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('model_name', modelName);

    const res = await safeFetch('/api/security/deep-learning/evaluate', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<SteganalysisEvaluateResponse>(res);
  },

  /**
   * Retrieves deep-learning steganalysis benchmark metrics if genuine models have been trained.
   */
  async getDeepLearningMetrics(): Promise<DeepLearningMetricsResponse> {
    const res = await safeFetch('/api/security/deep-learning/metrics');
    return handleResponse<DeepLearningMetricsResponse>(res);
  },

  /**
   * Simulates channel degradation (JPEG, Gaussian noise, Salt & Pepper, Gaussian blur)
   * and measures carrier BER, payload BER, and AES-256-GCM authentication verification.
   */
  async simulateChannelDegradation(
    imageFile: File,
    attackType: ChannelDegradationType,
    intensity: number,
    passphrase: string = '',
    seed: number = 42
  ): Promise<RobustnessSimulationResponse> {
    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('attack_type', attackType);
    formData.append('intensity', intensity.toString());
    formData.append('passphrase', passphrase);
    formData.append('seed', seed.toString());

    const res = await safeFetch('/api/security/robustness/simulate', {
      method: 'POST',
      body: formData,
    });

    return handleResponse<RobustnessSimulationResponse>(res);
  },

  /**
   * Retrieves genuine research dataset (BOSSbase 1.01, BOWS2) status and benchmark results.
   */
  async getDatasetsStatus(): Promise<DatasetsStatusResponse> {
    const res = await safeFetch('/api/security/datasets/status');
    return handleResponse<DatasetsStatusResponse>(res);
  },
};
