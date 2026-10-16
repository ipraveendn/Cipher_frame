/**
 * API Client Service for CipherFrame
 * Communicates with the FastAPI backend via Vite proxy (/api/*) in local development
 * or via VITE_API_BASE_URL in production hosting (e.g. Render).
 */

import type {
  EmbedResponse,
  ExtractResponse,
  MetricsResponse,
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
 * - In production hosting: uses VITE_API_BASE_URL (e.g., https://cipherframe-backend.onrender.com)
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
  // If cleanBase already ends with /api and path starts with /api, avoid duplicate /api/api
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
  async checkHealth(): Promise<{ status: string; app: string; version: string }> {
    const res = await safeFetch('/api/health');
    return handleResponse(res);
  },

  /**
   * Encrypts plaintext message with AES-256-GCM and embeds it into cover image 1-LSBs.
   * Returns lossless PNG stego image and empirical quality metrics.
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
   * Extracts encrypted payload from stego PNG, authenticates tag, and decrypts plaintext.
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
};
