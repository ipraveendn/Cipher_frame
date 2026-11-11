import React, { useState, useEffect } from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { MetricCard } from '../components/ui/MetricCard';
import { UploadDropzone } from '../components/ui/UploadDropzone';
import { StatusBadge } from '../components/ui/StatusBadge';
import { Button } from '../components/ui/Button';
import { EmptyState } from '../components/ui/EmptyState';
import { useToast } from '../context/ToastContext';
import { api, ApiError } from '../services/api';
import type {
  UploadedImageDetails,
  AnalysisResponse,
  CostMapResponse,
  ModelInfoResponse,
} from '../types';
import {
  Brain,
  Cpu,
  Layers,
  Activity,
  BarChart2,
  Sliders,
  RotateCcw,
  Sparkles,
} from 'lucide-react';

export const AIAnalysisPage: React.FC = () => {
  const { showToast } = useToast();

  const [coverImage, setCoverImage] = useState<UploadedImageDetails | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResponse | null>(null);
  const [costMapResult, setCostMapResult] = useState<CostMapResponse | null>(null);
  const [alphaCnn, setAlphaCnn] = useState<number>(0.65);
  const [targetCapacityRatio, setTargetCapacityRatio] = useState<number>(0.35);
  const [error, setError] = useState<string | null>(null);

  // Load model metadata on mount
  useEffect(() => {
    let isMounted = true;
    api
      .getModelInfo()
      .then((info) => {
        if (isMounted) setModelInfo(info);
      })
      .catch((err) => {
        console.warn('Could not load model info:', err);
      });
    return () => {
      isMounted = false;
    };
  }, []);

  const handleRunAnalysis = async () => {
    if (!coverImage) return;

    setIsAnalyzing(true);
    setError(null);

    try {
      // Execute spatial complexity analysis and AI cost map generation in parallel
      const [analysisData, costMapData] = await Promise.all([
        api.analyzeComplexity(coverImage.file, 5),
        api.getCostMapPreview(coverImage.file, alphaCnn, targetCapacityRatio),
      ]);

      setAnalysisResult(analysisData);
      setCostMapResult(costMapData);

      showToast({
        type: 'success',
        title: 'AI Analysis Complete',
        message: `Extracted spatial features & predicted distortion cost in ${costMapData.inference_time_ms} ms.`,
        duration: 4500,
      });
    } catch (err: unknown) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
          ? err.message
          : 'Failed to complete AI complexity analysis.';
      setError(msg);
      showToast({
        type: 'error',
        title: 'Analysis Failed',
        message: msg,
        duration: 5000,
      });
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleReset = () => {
    setCoverImage(null);
    setAnalysisResult(null);
    setCostMapResult(null);
    setError(null);
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      <PageHeader
        title="AI Spatial & Neural Analysis"
        description="Inspect image complexity, Sobel edge gradients, local entropy, and AI-predicted embedding distortion cost maps."
        badge={<StatusBadge variant="teal">Neural Feature Engine</StatusBadge>}
        actions={
          (coverImage || analysisResult) && (
            <Button variant="outline" size="sm" onClick={handleReset}>
              <RotateCcw className="w-4 h-4 mr-1.5" />
              Reset Analysis
            </Button>
          )
        }
      />

      {/* Model Telemetry Banner */}
      <Card className="border-[#CCFBF1] bg-[#F0FDFA]">
        <CardContent className="p-4 sm:p-5">
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-lg bg-[#0F766E] text-white flex items-center justify-center shrink-0">
                <Brain className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-bold text-[#0F766E]">
                    {modelInfo?.architecture || 'AdaptiveDistortionCNN (Residual FCN)'}
                  </h3>
                  <StatusBadge variant="teal" size="sm">
                    v{modelInfo?.model_version || '1.0.0-cpu-fcn'}
                  </StatusBadge>
                  {modelInfo?.weights_loaded ? (
                    <StatusBadge variant="teal" size="sm">
                      Weights Active
                    </StatusBadge>
                  ) : (
                    <StatusBadge variant="amber" size="sm">
                      Model Weights Default
                    </StatusBadge>
                  )}
                </div>
                <p className="text-xs text-[#134E4A] mt-0.5">
                  Lightweight CPU-optimized FCN (~{modelInfo?.parameters ? modelInfo.parameters.toLocaleString() : '10,985'} params) running locally on Intel CPU / Iris Xe.
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 text-xs font-medium text-[#0F766E] bg-white border border-[#99F6E4] px-3 py-1.5 rounded-md">
              <Cpu className="w-3.5 h-3.5" />
              <span>Inference Device: CPU</span>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Upload and Controls Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2">
          <Card>
            <CardContent className="p-5 sm:p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-[#111827]">Cover Carrier Image</h3>
                {coverImage && (
                  <span className="text-xs text-[#64748B]">
                    {coverImage.width}×{coverImage.height} px • {(coverImage.sizeBytes / 1024).toFixed(1)} KB
                  </span>
                )}
              </div>
              <UploadDropzone
                onImageSelected={(img) => {
                  setCoverImage(img);
                  setAnalysisResult(null);
                  setCostMapResult(null);
                  setError(null);
                }}
                selectedImage={coverImage}
                title="Select cover image for AI complexity analysis"
                subtitle="Supports PNG, JPG, WEBP (up to 25 MB)"
              />
            </CardContent>
          </Card>
        </div>

        <div>
          <Card className="h-full flex flex-col justify-between">
            <CardContent className="p-5 sm:p-6 space-y-4">
              <h3 className="text-sm font-bold text-[#111827] flex items-center gap-2">
                <Sliders className="w-4 h-4 text-[#0F766E]" />
                Analysis Parameters
              </h3>

              <div className="space-y-3 text-xs">
                <div>
                  <div className="flex justify-between text-[#475569] mb-1">
                    <span>CNN vs Spatial Weight (α):</span>
                    <span className="font-semibold text-[#0F766E]">{alphaCnn.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min="0.0"
                    max="1.0"
                    step="0.05"
                    value={alphaCnn}
                    onChange={(e) => setAlphaCnn(parseFloat(e.target.value))}
                    className="w-full accent-[#0F766E] cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-[#94A3B8]">
                    <span>100% Spatial</span>
                    <span>Balanced</span>
                    <span>100% CNN</span>
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-[#475569] mb-1">
                    <span>Target Embedding Capacity:</span>
                    <span className="font-semibold text-[#0F766E]">{(targetCapacityRatio * 100).toFixed(0)}%</span>
                  </div>
                  <input
                    type="range"
                    min="0.05"
                    max="0.80"
                    step="0.05"
                    value={targetCapacityRatio}
                    onChange={(e) => setTargetCapacityRatio(parseFloat(e.target.value))}
                    className="w-full accent-[#0F766E] cursor-pointer"
                  />
                  <p className="text-[11px] text-[#64748B] mt-1">
                    Simulates region selection mask for hiding up to {(targetCapacityRatio * 100).toFixed(0)}% payload density.
                  </p>
                </div>
              </div>

              {error && (
                <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-700">
                  {error}
                </div>
              )}

              <Button
                variant="primary"
                className="w-full"
                disabled={!coverImage || isAnalyzing}
                onClick={handleRunAnalysis}
              >
                {isAnalyzing ? (
                  <>
                    <Activity className="w-4 h-4 mr-2 animate-spin" />
                    Computing Feature Maps...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4 mr-2" />
                    Run AI Spatial Analysis
                  </>
                )}
              </Button>
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Analysis Results View */}
      {analysisResult && costMapResult ? (
        <div className="space-y-6">
          {/* Top Metric Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <MetricCard
              label="CPU Latency"
              value={`${costMapResult.inference_time_ms} ms`}
              subtext="Intel Iris Xe / CPU Execution"
              accent="teal"
            />
            <MetricCard
              label="Distortion Cost"
              value={costMapResult.mean_cost.toFixed(4)}
              subtext="Range [0.0 safe, 1.0 penalty]"
              accent="teal"
            />
            <MetricCard
              label="Selected Pixels"
              value={costMapResult.selected_pixels.toLocaleString()}
              subtext={`${(costMapResult.selection_ratio * 100).toFixed(1)}% of carrier`}
              accent="teal"
            />
            <MetricCard
              label="Spatial Complexity"
              value={analysisResult.mean_complexity.toFixed(4)}
              subtext="Multi-feature fusion score"
              accent="teal"
            />
          </div>

          {/* Region Statistics Breakdown Card */}
          <Card>
            <CardContent className="p-5 sm:p-6 space-y-3">
              <h3 className="text-sm font-bold text-[#111827] flex items-center gap-2">
                <BarChart2 className="w-4 h-4 text-[#0F766E]" />
                Region Categorization & Visual Masking Sensitivity
              </h3>
              <p className="text-xs text-[#64748B]">
                CipherFrame identifies regions where Human Visual Sensitivity (HVS) and steganalytic detection are minimized.
              </p>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 pt-2">
                <div className="p-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <span className="text-[11px] font-medium text-[#64748B]">Smooth (Protected)</span>
                  <p className="text-lg font-bold text-[#DC2626] mt-0.5">
                    {analysisResult.statistics.smooth_pct}%
                  </p>
                  <span className="text-[10px] text-[#94A3B8]">High embedding cost</span>
                </div>
                <div className="p-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <span className="text-[11px] font-medium text-[#64748B]">Medium Complexity</span>
                  <p className="text-lg font-bold text-[#D97706] mt-0.5">
                    {analysisResult.statistics.medium_pct}%
                  </p>
                  <span className="text-[10px] text-[#94A3B8]">Moderate embedding cost</span>
                </div>
                <div className="p-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <span className="text-[11px] font-medium text-[#64748B]">High Texture (Target)</span>
                  <p className="text-lg font-bold text-[#0F766E] mt-0.5">
                    {analysisResult.statistics.high_pct}%
                  </p>
                  <span className="text-[10px] text-[#0F766E]">Lowest distortion risk</span>
                </div>
                <div className="p-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <span className="text-[11px] font-medium text-[#64748B]">Edge Density</span>
                  <p className="text-lg font-bold text-[#4F46E5] mt-0.5">
                    {analysisResult.statistics.edge_pct}%
                  </p>
                  <span className="text-[10px] text-[#94A3B8]">Sobel gradient response</span>
                </div>
                <div className="p-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <span className="text-[11px] font-medium text-[#64748B]">Texture Roughness</span>
                  <p className="text-lg font-bold text-[#059669] mt-0.5">
                    {analysisResult.statistics.texture_pct}%
                  </p>
                  <span className="text-[10px] text-[#94A3B8]">High-frequency residual</span>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Visual Heatmaps 6-Panel Grid */}
          <div className="space-y-3">
            <h3 className="text-sm font-bold text-[#111827] flex items-center gap-2">
              <Layers className="w-4 h-4 text-[#0F766E]" />
              Real Backend Generated Feature & Cost Heatmaps
            </h3>
            <p className="text-xs text-[#64748B]">
              Every map below is generated in real time on the CPU backend using NumPy, SciPy, and PyTorch.
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5 pt-2">
              {/* 1. Original Cover */}
              <Card className="overflow-hidden">
                <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                  <span className="text-xs font-bold text-[#111827]">1. Cover Image</span>
                  <span className="text-[10px] text-[#64748B]">RGB Carrier</span>
                </div>
                <div className="p-3 bg-white flex items-center justify-center">
                  <img
                    src={coverImage?.previewUrl}
                    alt="Original Cover"
                    className="max-h-[220px] w-auto object-contain rounded border border-[#E2E8F0]"
                  />
                </div>
                <div className="px-3 py-2 bg-[#F8FAFC] text-[11px] text-[#64748B] border-t border-[#E2E8F0]">
                  Original spatial pixel distribution prior to embedding.
                </div>
              </Card>

              {/* 2. Sobel Edge Map */}
              <Card className="overflow-hidden">
                <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                  <span className="text-xs font-bold text-[#111827]">2. Sobel Edge Map</span>
                  <span className="text-[10px] text-[#64748B]">Magma Colormap</span>
                </div>
                <div className="p-3 bg-white flex items-center justify-center">
                  <img
                    src={analysisResult.edge_map_base64}
                    alt="Sobel Edge Map"
                    className="max-h-[220px] w-auto object-contain rounded border border-[#E2E8F0]"
                  />
                </div>
                <div className="px-3 py-2 bg-[#F8FAFC] text-[11px] text-[#64748B] border-t border-[#E2E8F0]">
                  G = √(Gx² + Gy²). Bright contours represent strong gradients.
                </div>
              </Card>

              {/* 3. Texture Roughness Map */}
              <Card className="overflow-hidden">
                <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                  <span className="text-xs font-bold text-[#111827]">3. Texture Roughness Map</span>
                  <span className="text-[10px] text-[#64748B]">Viridis Colormap</span>
                </div>
                <div className="p-3 bg-white flex items-center justify-center">
                  <img
                    src={analysisResult.texture_map_base64}
                    alt="Texture Map"
                    className="max-h-[220px] w-auto object-contain rounded border border-[#E2E8F0]"
                  />
                </div>
                <div className="px-3 py-2 bg-[#F8FAFC] text-[11px] text-[#64748B] border-t border-[#E2E8F0]">
                  High-frequency residual after Gaussian smoothing + local std dev.
                </div>
              </Card>

              {/* 4. Combined Spatial Complexity */}
              <Card className="overflow-hidden">
                <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                  <span className="text-xs font-bold text-[#111827]">4. Combined Complexity Map</span>
                  <span className="text-[10px] text-[#64748B]">Normalized [0, 1]</span>
                </div>
                <div className="p-3 bg-white flex items-center justify-center">
                  <img
                    src={analysisResult.complexity_map_base64}
                    alt="Complexity Map"
                    className="max-h-[220px] w-auto object-contain rounded border border-[#E2E8F0]"
                  />
                </div>
                <div className="px-3 py-2 bg-[#F8FAFC] text-[11px] text-[#64748B] border-t border-[#E2E8F0]">
                  Weighted fusion of edges, local variance, entropy, and texture.
                </div>
              </Card>

              {/* 5. AI Predicted Distortion Cost Map */}
              <Card className="overflow-hidden">
                <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                  <span className="text-xs font-bold text-[#111827]">5. AI Cost Map (Distortion)</span>
                  <span className="text-[10px] text-[#64748B]">Jet Colormap</span>
                </div>
                <div className="p-3 bg-white flex items-center justify-center">
                  <img
                    src={costMapResult.final_cost_map_base64}
                    alt="AI Cost Map"
                    className="max-h-[220px] w-auto object-contain rounded border border-[#E2E8F0]"
                  />
                </div>
                <div className="px-3 py-2 bg-[#F8FAFC] text-[11px] text-[#64748B] border-t border-[#E2E8F0]">
                  Blue = lowest expected distortion (safe); Red = severe penalty (smooth).
                </div>
              </Card>

              {/* 6. Selected Embedding Regions Overlay */}
              <Card className="overflow-hidden">
                <div className="p-3 border-b border-[#E2E8F0] bg-[#F8FAFC] flex justify-between items-center">
                  <span className="text-xs font-bold text-[#0F766E]">6. Selected Embedding Mask</span>
                  <span className="text-[10px] font-semibold text-[#0F766E]">Teal Highlight</span>
                </div>
                <div className="p-3 bg-white flex items-center justify-center">
                  <img
                    src={costMapResult.selected_overlay_base64}
                    alt="Selected Region Overlay"
                    className="max-h-[220px] w-auto object-contain rounded border border-[#E2E8F0]"
                  />
                </div>
                <div className="px-3 py-2 bg-[#F0FDFA] text-[11px] text-[#0F766E] border-t border-[#CCFBF1]">
                  Target pixels prioritized for embedding, avoiding smooth areas.
                </div>
              </Card>
            </div>
          </div>
        </div>
      ) : (
        <Card className="p-8 sm:p-12 text-center">
          <EmptyState
            title="No Image Analyzed Yet"
            description="Upload an image and run the AI spatial analysis to inspect edge maps, texture roughness, local entropy, and neural distortion cost predictions."
            icon={<Brain className="w-10 h-10 text-[#94A3B8]" />}
          />
        </Card>
      )}
    </div>
  );
};
