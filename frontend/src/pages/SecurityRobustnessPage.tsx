import React, { useState, useEffect } from 'react';
import { PageHeader } from '../components/ui/PageHeader';
import { Card, CardContent } from '../components/ui/Card';
import { MetricCard } from '../components/ui/MetricCard';
import { UploadDropzone } from '../components/ui/UploadDropzone';
import { StatusBadge } from '../components/ui/StatusBadge';
import { Button } from '../components/ui/Button';
import { EmptyState } from '../components/ui/EmptyState';
import { PasswordInput } from '../components/ui/PasswordInput';
import { useToast } from '../context/ToastContext';
import { api, ApiError } from '../services/api';
import type {
  UploadedImageDetails,
  SecurityModelsStatusResponse,
  SteganalysisEvaluateResponse,
  DeepLearningMetricsResponse,
  RobustnessSimulationResponse,
  DatasetsStatusResponse,
  ChannelDegradationType,
  SecurityModelCard,
} from '../types';
import {
  ShieldAlert,
  Activity,
  Sliders,
  Database,
  Cpu,
  CheckCircle2,
  Lock,
  RefreshCw,
  FileText,
  Radio,
  Zap,
} from 'lucide-react';

type SectionTab = 'steganalysis' | 'robustness' | 'benchmarks' | 'models';

export const SecurityRobustnessPage: React.FC = () => {
  const { showToast } = useToast();

  const [activeSection, setActiveSection] = useState<SectionTab>('steganalysis');

  // Backend state
  const [modelStatusData, setModelStatusData] = useState<SecurityModelsStatusResponse | null>(null);
  const [datasetData, setDatasetData] = useState<DatasetsStatusResponse | null>(null);
  const [dlMetrics, setDlMetrics] = useState<DeepLearningMetricsResponse | null>(null);
  const [isLoadingStatus, setIsLoadingStatus] = useState<boolean>(true);

  // Steganalysis tab state
  const [stegoImage, setStegoImage] = useState<UploadedImageDetails | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>('xunet');
  const [isEvaluating, setIsEvaluating] = useState<boolean>(false);
  const [evaluationResult, setEvaluationResult] = useState<SteganalysisEvaluateResponse | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);

  // Channel Robustness tab state
  const [robustnessImage, setRobustnessImage] = useState<UploadedImageDetails | null>(null);
  const [attackType, setAttackType] = useState<ChannelDegradationType>('jpeg');
  const [attackIntensity, setAttackIntensity] = useState<number>(80);
  const [passphrase, setPassphrase] = useState<string>('');
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const [robustnessResult, setRobustnessResult] = useState<RobustnessSimulationResponse | null>(null);
  const [robustnessError, setRobustnessError] = useState<string | null>(null);

  // Initial load of backend models & dataset status
  useEffect(() => {
    let isMounted = true;
    Promise.allSettled([
      api.getSecurityModelsStatus(),
      api.getDatasetsStatus(),
      api.getDeepLearningMetrics(),
    ])
      .then(([statusRes, datasetsRes, metricsRes]) => {
        if (!isMounted) return;
        if (statusRes.status === 'fulfilled') {
          setModelStatusData(statusRes.value);
        }
        if (datasetsRes.status === 'fulfilled') {
          setDatasetData(datasetsRes.value);
        }
        if (metricsRes.status === 'fulfilled') {
          setDlMetrics(metricsRes.value);
        }
        setIsLoadingStatus(false);
      })
      .catch((err) => {
        if (isMounted) {
          console.warn('Failed to load security model statuses:', err);
          setIsLoadingStatus(false);
        }
      });

    return () => {
      isMounted = false;
    };
  }, []);

  // Adjust intensity default and bounds on attack type change
  const handleAttackTypeChange = (newType: ChannelDegradationType) => {
    setAttackType(newType);
    setRobustnessResult(null);
    setRobustnessError(null);
    switch (newType) {
      case 'jpeg':
        setAttackIntensity(80);
        break;
      case 'gaussian_noise':
        setAttackIntensity(1.5);
        break;
      case 'salt_pepper':
        setAttackIntensity(0.005);
        break;
      case 'gaussian_blur':
        setAttackIntensity(0.8);
        break;
    }
  };

  // Run Steganalysis evaluation
  const handleRunEvaluation = async () => {
    if (!stegoImage) return;

    // Verify model availability
    const modelCard = modelStatusData?.model_cards?.[selectedModel];
    if (!modelCard?.is_trained) {
      showToast({
        type: 'warning',
        title: 'Training Pending',
        message: `Model '${modelCard?.name || selectedModel}' has not been trained on genuine datasets. Uncalibrated inference is prohibited.`,
      });
      return;
    }

    setIsEvaluating(true);
    setEvalError(null);
    setEvaluationResult(null);

    try {
      const res = await api.evaluateSteganalysis(stegoImage.file, selectedModel);
      setEvaluationResult(res);
      showToast({
        type: 'success',
        title: 'Steganalysis Completed',
        message: `Classification: ${res.prediction.toUpperCase()} (Confidence: ${(res.confidence * 100).toFixed(1)}%)`,
      });
    } catch (err: unknown) {
      const message = err instanceof ApiError ? err.message : 'Steganalysis evaluation failed.';
      setEvalError(message);
      showToast({
        type: 'error',
        title: 'Evaluation Error',
        message,
      });
    } finally {
      setIsEvaluating(false);
    }
  };

  // Run Robustness simulation
  const handleRunRobustnessSimulation = async () => {
    if (!robustnessImage) return;

    setIsSimulating(true);
    setRobustnessError(null);
    setRobustnessResult(null);

    try {
      const res = await api.simulateChannelDegradation(
        robustnessImage.file,
        attackType,
        attackIntensity,
        passphrase,
        42
      );
      setRobustnessResult(res);
      showToast({
        type: res.extraction_success ? 'success' : 'info',
        title: 'Simulation Complete',
        message: `Attack: ${res.parameter_name} = ${res.parameter_value}. Auth status: ${res.auth_status}`,
      });
    } catch (err: unknown) {
      const message = err instanceof ApiError ? err.message : 'Channel degradation simulation failed.';
      setRobustnessError(message);
      showToast({
        type: 'error',
        title: 'Simulation Error',
        message,
      });
    } finally {
      setIsSimulating(false);
    }
  };

  // Helper for model cards
  const modelsList: SecurityModelCard[] = [
    modelStatusData?.model_cards?.srm_ridge || {
      id: 'srm_ridge',
      name: 'SRM Ridge',
      architecture: '30-Filter Linear SRM (5,070-D) + L2 Ridge Classifier (Platt Scaled)',
      implemented: true,
      checkpoint_available: false,
      checkpoint_verified: false,
      is_trained: false,
      inference_available: false,
      compute_device: 'CPU',
      feature_dimension: 5070,
      status_label: 'Training Pending',
    },
    modelStatusData?.model_cards?.srm_fld || {
      id: 'srm_fld',
      name: 'SRM FLD',
      architecture: '30-Filter Linear SRM (5,070-D) + Fisher Linear Discriminant Ensemble',
      implemented: true,
      checkpoint_available: false,
      checkpoint_verified: false,
      is_trained: false,
      inference_available: false,
      compute_device: 'CPU',
      feature_dimension: 5070,
      status_label: 'Training Pending',
    },
    modelStatusData?.model_cards?.xunet || {
      id: 'xunet',
      name: 'Xu-Net',
      architecture: 'XuNet (5x5 KV Filter, ABS, BatchNorm, Tanh, Global Adaptive Pooling)',
      implemented: true,
      checkpoint_available: false,
      checkpoint_verified: false,
      is_trained: false,
      inference_available: false,
      compute_device: modelStatusData?.hardware?.cuda_available ? 'CUDA' : 'CPU',
      status_label: 'Training Pending',
    },
    modelStatusData?.model_cards?.yedroudj_net || {
      id: 'yedroudj_net',
      name: 'Yedroudj-Net',
      architecture: 'YedroudjNet (30 SRM Filter Bank, Truncation T=8, 5 Conv Blocks, Adaptive Pooling)',
      implemented: true,
      checkpoint_available: false,
      checkpoint_verified: false,
      is_trained: false,
      inference_available: false,
      compute_device: modelStatusData?.hardware?.cuda_available ? 'CUDA' : 'CPU',
      status_label: 'Training Pending',
    },
  ];

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <PageHeader
        title="Security & Steganalysis Robustness"
        description="Empirical steganalysis defense benchmarking, channel distortion resilience, and academic dataset evaluation"
        badge={
          <StatusBadge variant="teal" size="sm">
            Milestone 3
          </StatusBadge>
        }
      />

      {/* Navigation Sub-Tabs */}
      <div className="flex border-b border-[#E2E8F0] space-x-1 sm:space-x-4 overflow-x-auto pb-px">
        <button
          onClick={() => setActiveSection('steganalysis')}
          className={`flex items-center gap-2 py-3 px-3 sm:px-4 text-xs sm:text-sm font-semibold border-b-2 transition-colors whitespace-nowrap ${
            activeSection === 'steganalysis'
              ? 'border-[#0F766E] text-[#0F766E]'
              : 'border-transparent text-[#64748B] hover:text-[#111827] hover:border-[#CBD5E1]'
          }`}
        >
          <ShieldAlert className="w-4 h-4" />
          <span>Steganalysis Resistance</span>
        </button>

        <button
          onClick={() => setActiveSection('robustness')}
          className={`flex items-center gap-2 py-3 px-3 sm:px-4 text-xs sm:text-sm font-semibold border-b-2 transition-colors whitespace-nowrap ${
            activeSection === 'robustness'
              ? 'border-[#0F766E] text-[#0F766E]'
              : 'border-transparent text-[#64748B] hover:text-[#111827] hover:border-[#CBD5E1]'
          }`}
        >
          <Activity className="w-4 h-4" />
          <span>Channel Robustness</span>
        </button>

        <button
          onClick={() => setActiveSection('benchmarks')}
          className={`flex items-center gap-2 py-3 px-3 sm:px-4 text-xs sm:text-sm font-semibold border-b-2 transition-colors whitespace-nowrap ${
            activeSection === 'benchmarks'
              ? 'border-[#0F766E] text-[#0F766E]'
              : 'border-transparent text-[#64748B] hover:text-[#111827] hover:border-[#CBD5E1]'
          }`}
        >
          <Database className="w-4 h-4" />
          <span>Dataset Benchmarks</span>
        </button>

        <button
          onClick={() => setActiveSection('models')}
          className={`flex items-center gap-2 py-3 px-3 sm:px-4 text-xs sm:text-sm font-semibold border-b-2 transition-colors whitespace-nowrap ${
            activeSection === 'models'
              ? 'border-[#0F766E] text-[#0F766E]'
              : 'border-transparent text-[#64748B] hover:text-[#111827] hover:border-[#CBD5E1]'
          }`}
        >
          <Cpu className="w-4 h-4" />
          <span>Model Status</span>
          <StatusBadge variant="teal" size="sm" className="ml-1 text-[10px]">
            4 Models
          </StatusBadge>
        </button>
      </div>

      {/* Loading state banner */}
      {isLoadingStatus && (
        <div className="flex items-center gap-2 p-3 bg-white rounded-lg border border-[#E2E8F0] text-xs text-[#64748B]">
          <RefreshCw className="w-4 h-4 animate-spin text-[#0F766E]" />
          <span>Synchronizing model checkpoints and research dataset statuses...</span>
        </div>
      )}

      {/* SECTION 1: STEGANALYSIS RESISTANCE */}
      {activeSection === 'steganalysis' && (
        <div className="space-y-6">
          {/* Method Comparison Card */}
          <Card>
            <CardContent className="p-6">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-[#E2E8F0] pb-4 mb-6">
                <div>
                  <h3 className="text-base font-bold text-[#111827]">
                    Embedding Method Resistance Comparison
                  </h3>
                  <p className="text-xs text-[#64748B] mt-1">
                    Theoretical and empirical detectability against modern spatial rich models and deep convolutional neural networks.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-medium text-[#64748B]">Payload Rate Target:</span>
                  <span className="text-xs font-bold text-[#0F766E] bg-[#F0FDFA] px-2.5 py-1 rounded-md border border-[#CCFBF1]">
                    0.20 – 0.40 bpp
                  </span>
                </div>
              </div>

              {/* Side-by-side comparison table */}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC]">
                      <th className="py-3 px-4 font-semibold text-[#475569]">Evaluation Criteria</th>
                      <th className="py-3 px-4 font-semibold text-[#475569]">Conventional Sequential 1-LSB</th>
                      <th className="py-3 px-4 font-semibold text-[#0F766E]">CipherFrame AI-Adaptive 1-LSB</th>
                      <th className="py-3 px-4 font-semibold text-[#475569]">Advantage</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E8F0] text-[#334155]">
                    <tr>
                      <td className="py-3 px-4 font-medium text-[#111827]">Spatial Residual Signatures</td>
                      <td className="py-3 px-4 text-[#DC2626]">Periodic contiguous LSB shifts in smooth regions</td>
                      <td className="py-3 px-4 text-[#0F766E] font-medium">Confined to high-frequency textures &amp; edges</td>
                      <td className="py-3 px-4">
                        <StatusBadge variant="green" size="sm">High Suppression</StatusBadge>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-3 px-4 font-medium text-[#111827]">SRM Co-occurrence Anomaly (30 Filters)</td>
                      <td className="py-3 px-4 text-[#DC2626]">Severe statistical histogram displacement (Low P_E)</td>
                      <td className="py-3 px-4 text-[#0F766E] font-medium">Residuals masked within natural edge variance</td>
                      <td className="py-3 px-4">
                        <StatusBadge variant="green" size="sm">Elevated P_E Error</StatusBadge>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-3 px-4 font-medium text-[#111827]">Xu-Net KV Residual Detection</td>
                      <td className="py-3 px-4 text-[#DC2626]">Easily detected via high-pass pre-filtering</td>
                      <td className="py-3 px-4 text-[#0F766E] font-medium">Minimizes cost along high-pass kernel gradients</td>
                      <td className="py-3 px-4">
                        <StatusBadge variant="green" size="sm">Reduced Confidence</StatusBadge>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-3 px-4 font-medium text-[#111827]">Yedroudj-Net Multi-scale Features</td>
                      <td className="py-3 px-4 text-[#DC2626]">High detectability across low and mid frequency bands</td>
                      <td className="py-3 px-4 text-[#0F766E] font-medium">Dual-objective CNN cost map avoids uniform tracts</td>
                      <td className="py-3 px-4">
                        <StatusBadge variant="green" size="sm">Superior Concealment</StatusBadge>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-3 px-4 font-medium text-[#111827]">Traversal Predictability</td>
                      <td className="py-3 px-4 text-[#DC2626]">Raster scan sequence (Row-major)</td>
                      <td className="py-3 px-4 text-[#0F766E] font-medium">Cryptographic HKDF-SHA256 Pseudo-random Permutation</td>
                      <td className="py-3 px-4">
                        <StatusBadge variant="teal" size="sm">Non-sequential</StatusBadge>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>

          {/* Steganalysis Test Bench */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left: Input & Model Selection */}
            <div className="lg:col-span-6 space-y-4">
              <Card>
                <CardContent className="p-6 space-y-5">
                  <div>
                    <h4 className="text-sm font-bold text-[#111827] flex items-center gap-2">
                      <Radio className="w-4 h-4 text-[#0F766E]" />
                      <span>Steganalysis Detection Bench</span>
                    </h4>
                    <p className="text-xs text-[#64748B] mt-1">
                      Upload an image to evaluate spatial residual patterns with a target steganalytic classifier.
                    </p>
                  </div>

                  <UploadDropzone
                    title="Upload Carrier / Stego Image"
                    subtitle="PNG or JPEG image to evaluate with spatial steganalysis"
                    onImageSelected={setStegoImage}
                    selectedImage={stegoImage}
                  />

                  {/* Model Selector */}
                  <div className="space-y-2">
                    <label className="block text-xs font-semibold text-[#334155]">
                      Steganalytic Detection Method
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      {modelsList.map((m) => {
                        const isSelected = selectedModel === m.id;
                        return (
                          <button
                            key={m.id}
                            type="button"
                            onClick={() => setSelectedModel(m.id)}
                            className={`p-3 rounded-lg border text-left transition-all ${
                              isSelected
                                ? 'border-[#0F766E] bg-[#F0FDFA] ring-1 ring-[#0F766E]'
                                : 'border-[#E2E8F0] bg-white hover:bg-[#F8FAFC]'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-[#111827]">{m.name}</span>
                              <span
                                className={`w-2 h-2 rounded-full ${
                                  m.is_trained ? 'bg-[#10B981]' : 'bg-[#F59E0B]'
                                }`}
                              />
                            </div>
                            <span className="block text-[11px] text-[#64748B] mt-1 truncate">
                              {m.compute_device} &bull; {m.is_trained ? 'Trained' : 'Training Pending'}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Status Banner */}
                  {selectedModel && (
                    <div className="p-3 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] space-y-1">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-[#111827]">
                          Selected Model Status:
                        </span>
                        <StatusBadge
                          variant={
                            modelsList.find((m) => m.id === selectedModel)?.is_trained
                              ? 'green'
                              : 'amber'
                          }
                          size="sm"
                        >
                          {modelsList.find((m) => m.id === selectedModel)?.is_trained
                            ? 'Operational'
                            : 'Training Pending'}
                        </StatusBadge>
                      </div>
                      <p className="text-[11px] text-[#64748B]">
                        {modelsList.find((m) => m.id === selectedModel)?.is_trained
                          ? 'Model checkpoint loaded and cryptographic integrity verified.'
                          : 'Awaiting genuine photographic training on BOSSbase 1.01 or BOWS2. Evaluation is locked per research integrity guardrails.'}
                      </p>
                    </div>
                  )}

                  {evalError && (
                    <div className="p-3 rounded-lg bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#DC2626]">
                      {evalError}
                    </div>
                  )}

                  <Button
                    onClick={handleRunEvaluation}
                    disabled={
                      !stegoImage ||
                      isEvaluating ||
                      !modelsList.find((m) => m.id === selectedModel)?.is_trained
                    }
                    className="w-full flex items-center justify-center gap-2"
                  >
                    {isEvaluating ? (
                      <>
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        <span>Extracting Features &amp; Classifying...</span>
                      </>
                    ) : (
                      <>
                        <Zap className="w-4 h-4" />
                        <span>Run Steganalytic Inspection</span>
                      </>
                    )}
                  </Button>
                </CardContent>
              </Card>
            </div>

            {/* Right: Results or Empty / Pending State */}
            <div className="lg:col-span-6 space-y-4">
              {evaluationResult ? (
                <Card>
                  <CardContent className="p-6 space-y-5">
                    <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-3">
                      <div>
                        <h4 className="text-sm font-bold text-[#111827]">Detection Output</h4>
                        <span className="text-xs text-[#64748B]">
                          Model: {evaluationResult.model_name}
                        </span>
                      </div>
                      <StatusBadge
                        variant={evaluationResult.prediction === 'stego' ? 'red' : 'green'}
                        size="md"
                      >
                        {evaluationResult.prediction === 'stego'
                          ? 'Stego Carrier Detected'
                          : 'Cover Carrier Classified'}
                      </StatusBadge>
                    </div>

                    <div className="grid grid-cols-2 gap-4">
                      <MetricCard
                        label="Classifier Confidence"
                        value={`${(evaluationResult.confidence * 100).toFixed(2)}%`}
                        subtext="Posterior probability margin"
                      />
                      <MetricCard
                        label="Inference Latency"
                        value={`${evaluationResult.inference_time_ms} ms`}
                        subtext="Feature extraction + model forward"
                      />
                    </div>

                    {/* Probability Distribution Bar */}
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs font-semibold text-[#334155]">
                        <span>P(Cover): {(evaluationResult.probabilities.cover * 100).toFixed(1)}%</span>
                        <span>P(Stego): {(evaluationResult.probabilities.stego * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-3 w-full bg-[#E2E8F0] rounded-full overflow-hidden flex">
                        <div
                          className="bg-[#10B981] transition-all duration-300"
                          style={{ width: `${evaluationResult.probabilities.cover * 100}%` }}
                        />
                        <div
                          className="bg-[#EF4444] transition-all duration-300"
                          style={{ width: `${evaluationResult.probabilities.stego * 100}%` }}
                        />
                      </div>
                    </div>
                  </CardContent>
                </Card>
              ) : (
                <Card className="h-full flex items-center justify-center min-h-[320px]">
                  <CardContent className="p-6 text-center">
                    <EmptyState
                      icon={<ShieldAlert className="w-10 h-10 text-[#94A3B8]" />}
                      title="Steganalysis Engine Ready"
                      description="Select a detection model above. When models are awaiting genuine photographic training on BOSSbase 1.01 or BOWS2, evaluation is protected to guarantee zero fabricated results."
                    />
                  </CardContent>
                </Card>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SECTION 2: CHANNEL ROBUSTNESS */}
      {activeSection === 'robustness' && (
        <div className="space-y-6">
          {/* Header Info */}
          <div className="bg-white p-4 rounded-xl border border-[#E2E8F0] flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-lg bg-[#F0FDFA] border border-[#CCFBF1] flex items-center justify-center text-[#0F766E]">
                <Activity className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-[#111827]">
                  Lossy Transmission &amp; Channel Degradation Engine
                </h3>
                <p className="text-xs text-[#64748B]">
                  Simulates lossy compression, additive noise, and spatial blur with carrier and payload bit-error measurements.
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-[#0F766E] bg-[#F0FDFA] px-2.5 py-1 rounded-md border border-[#CCFBF1]">
                AES-256-GCM Integrity Engine
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left Column: Attack Setup */}
            <div className="lg:col-span-5 space-y-4">
              <Card>
                <CardContent className="p-6 space-y-5">
                  <h4 className="text-sm font-bold text-[#111827] flex items-center gap-2">
                    <Sliders className="w-4 h-4 text-[#0F766E]" />
                    <span>Attack Parameters</span>
                  </h4>

                  {/* Stego Image Upload */}
                  <UploadDropzone
                    title="Upload Stego Image"
                    subtitle="PNG image carrier containing embedded secret"
                    onImageSelected={setRobustnessImage}
                    selectedImage={robustnessImage}
                  />

                  {/* Channel Degradation Type Buttons */}
                  <div className="space-y-2">
                    <label className="block text-xs font-semibold text-[#334155]">
                      Channel Degradation Mechanism
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        type="button"
                        onClick={() => handleAttackTypeChange('jpeg')}
                        className={`p-2.5 text-xs font-medium rounded-lg border text-left transition-all ${
                          attackType === 'jpeg'
                            ? 'border-[#0F766E] bg-[#F0FDFA] text-[#0F766E] font-semibold'
                            : 'border-[#E2E8F0] bg-white text-[#475569] hover:bg-[#F8FAFC]'
                        }`}
                      >
                        JPEG Compression
                      </button>
                      <button
                        type="button"
                        onClick={() => handleAttackTypeChange('gaussian_noise')}
                        className={`p-2.5 text-xs font-medium rounded-lg border text-left transition-all ${
                          attackType === 'gaussian_noise'
                            ? 'border-[#0F766E] bg-[#F0FDFA] text-[#0F766E] font-semibold'
                            : 'border-[#E2E8F0] bg-white text-[#475569] hover:bg-[#F8FAFC]'
                        }`}
                      >
                        Gaussian Noise
                      </button>
                      <button
                        type="button"
                        onClick={() => handleAttackTypeChange('salt_pepper')}
                        className={`p-2.5 text-xs font-medium rounded-lg border text-left transition-all ${
                          attackType === 'salt_pepper'
                            ? 'border-[#0F766E] bg-[#F0FDFA] text-[#0F766E] font-semibold'
                            : 'border-[#E2E8F0] bg-white text-[#475569] hover:bg-[#F8FAFC]'
                        }`}
                      >
                        Salt &amp; Pepper Noise
                      </button>
                      <button
                        type="button"
                        onClick={() => handleAttackTypeChange('gaussian_blur')}
                        className={`p-2.5 text-xs font-medium rounded-lg border text-left transition-all ${
                          attackType === 'gaussian_blur'
                            ? 'border-[#0F766E] bg-[#F0FDFA] text-[#0F766E] font-semibold'
                            : 'border-[#E2E8F0] bg-white text-[#475569] hover:bg-[#F8FAFC]'
                        }`}
                      >
                        Gaussian Blur (3x3)
                      </button>
                    </div>
                  </div>

                  {/* Intensity Slider */}
                  <div className="space-y-2 p-3 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg">
                    <div className="flex justify-between items-center text-xs">
                      <span className="font-semibold text-[#111827]">
                        {attackType === 'jpeg' && 'JPEG Quality Factor (Q)'}
                        {attackType === 'gaussian_noise' && 'Noise Standard Deviation (σ)'}
                        {attackType === 'salt_pepper' && 'Impulse Density (p)'}
                        {attackType === 'gaussian_blur' && 'Blur Sigma (σ, 3x3 kernel)'}
                      </span>
                      <span className="font-bold text-[#0F766E] bg-white px-2 py-0.5 rounded border border-[#E2E8F0]">
                        {attackType === 'salt_pepper'
                          ? attackIntensity.toFixed(3)
                          : attackIntensity.toFixed(1)}
                      </span>
                    </div>

                    {attackType === 'jpeg' && (
                      <input
                        type="range"
                        min="50"
                        max="95"
                        step="1"
                        value={attackIntensity}
                        onChange={(e) => setAttackIntensity(Number(e.target.value))}
                        className="w-full accent-[#0F766E]"
                      />
                    )}
                    {attackType === 'gaussian_noise' && (
                      <input
                        type="range"
                        min="0.5"
                        max="5.0"
                        step="0.1"
                        value={attackIntensity}
                        onChange={(e) => setAttackIntensity(Number(e.target.value))}
                        className="w-full accent-[#0F766E]"
                      />
                    )}
                    {attackType === 'salt_pepper' && (
                      <input
                        type="range"
                        min="0.001"
                        max="0.02"
                        step="0.001"
                        value={attackIntensity}
                        onChange={(e) => setAttackIntensity(Number(e.target.value))}
                        className="w-full accent-[#0F766E]"
                      />
                    )}
                    {attackType === 'gaussian_blur' && (
                      <input
                        type="range"
                        min="0.5"
                        max="1.0"
                        step="0.05"
                        value={attackIntensity}
                        onChange={(e) => setAttackIntensity(Number(e.target.value))}
                        className="w-full accent-[#0F766E]"
                      />
                    )}
                  </div>

                  {/* Optional Passphrase for AES Authentication Check */}
                  <div className="space-y-1.5">
                    <PasswordInput
                      id="robustness-passphrase"
                      label="Stego Passphrase (Optional for Auth Verification)"
                      value={passphrase}
                      onChange={(e) => setPassphrase(e.target.value)}
                      placeholder="Enter passphrase used during embedding..."
                    />
                    <p className="text-[11px] text-[#64748B]">
                      When provided, tests authentic payload extraction and AES-256-GCM tamper evidence.
                    </p>
                  </div>

                  {robustnessError && (
                    <div className="p-3 rounded-lg bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#DC2626]">
                      {robustnessError}
                    </div>
                  )}

                  <Button
                    onClick={handleRunRobustnessSimulation}
                    disabled={!robustnessImage || isSimulating}
                    className="w-full flex items-center justify-center gap-2"
                  >
                    {isSimulating ? (
                      <>
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        <span>Simulating Channel Distortion...</span>
                      </>
                    ) : (
                      <>
                        <Activity className="w-4 h-4" />
                        <span>Execute Robustness Degradation</span>
                      </>
                    )}
                  </Button>
                </CardContent>
              </Card>
            </div>

            {/* Right Column: Degraded Output & BER Telemetry */}
            <div className="lg:col-span-7 space-y-4">
              {robustnessResult ? (
                <div className="space-y-4">
                  {/* Side-by-side Images */}
                  <Card>
                    <CardContent className="p-6 space-y-4">
                      <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-3">
                        <h4 className="text-sm font-bold text-[#111827]">Visual Comparison</h4>
                        <span className="text-xs text-[#64748B]">
                          Latency: {robustnessResult.latency_ms} ms
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-4">
                        <div className="space-y-1.5 text-center">
                          <span className="text-xs font-semibold text-[#475569]">
                            Original Stego Image
                          </span>
                          <div className="w-full aspect-square rounded-lg border border-[#E2E8F0] overflow-hidden bg-[#F8FAFC] flex items-center justify-center">
                            {robustnessImage?.previewUrl && (
                              <img
                                src={robustnessImage.previewUrl}
                                alt="Original Stego"
                                className="w-full h-full object-contain"
                              />
                            )}
                          </div>
                        </div>

                        <div className="space-y-1.5 text-center">
                          <span className="text-xs font-semibold text-[#475569]">
                            Degraded Stego ({robustnessResult.parameter_name} ={' '}
                            {robustnessResult.parameter_value})
                          </span>
                          <div className="w-full aspect-square rounded-lg border border-[#E2E8F0] overflow-hidden bg-[#F8FAFC] flex items-center justify-center">
                            <img
                              src={robustnessResult.degraded_image_base64}
                              alt="Degraded Stego"
                              className="w-full h-full object-contain"
                            />
                          </div>
                        </div>
                      </div>

                      {/* Image Quality Metrics */}
                      <div className="grid grid-cols-3 gap-3 pt-2">
                        <div className="p-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] text-center">
                          <span className="text-[11px] text-[#64748B] block">PSNR Degraded</span>
                          <span className="text-sm font-bold text-[#111827]">
                            {robustnessResult.psnr === Infinity
                              ? '∞ dB'
                              : `${robustnessResult.psnr.toFixed(2)} dB`}
                          </span>
                        </div>
                        <div className="p-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] text-center">
                          <span className="text-[11px] text-[#64748B] block">SSIM Degraded</span>
                          <span className="text-sm font-bold text-[#111827]">
                            {robustnessResult.ssim.toFixed(4)}
                          </span>
                        </div>
                        <div className="p-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] text-center">
                          <span className="text-[11px] text-[#64748B] block">MSE Degraded</span>
                          <span className="text-sm font-bold text-[#111827]">
                            {robustnessResult.mse.toFixed(2)}
                          </span>
                        </div>
                      </div>
                    </CardContent>
                  </Card>

                  {/* BER & Cryptographic Authentication Card */}
                  <Card>
                    <CardContent className="p-6 space-y-4">
                      <h4 className="text-sm font-bold text-[#111827] flex items-center justify-between border-b border-[#E2E8F0] pb-3">
                        <span className="flex items-center gap-2">
                          <Lock className="w-4 h-4 text-[#0F766E]" />
                          <span>Bit Error Rate &amp; Authentication Status</span>
                        </span>
                        <StatusBadge
                          variant={
                            robustnessResult.auth_status === 'AUTHENTICATED_AND_VERIFIED'
                              ? 'green'
                              : robustnessResult.auth_status ===
                                'AUTHENTICATION_FAILED_TAMPER_DETECTED'
                              ? 'red'
                              : robustnessResult.auth_status ===
                                'HEADER_CORRUPTED_EXTRACTION_FAILED'
                              ? 'amber'
                              : 'neutral'
                          }
                          size="md"
                        >
                          {robustnessResult.auth_status === 'AUTHENTICATED_AND_VERIFIED' &&
                            'AES-256-GCM Verified'}
                          {robustnessResult.auth_status ===
                            'AUTHENTICATION_FAILED_TAMPER_DETECTED' &&
                            'Tamper Detected (Auth Tag Mismatch)'}
                          {robustnessResult.auth_status ===
                            'HEADER_CORRUPTED_EXTRACTION_FAILED' &&
                            'Carrier Header Destroyed'}
                          {robustnessResult.auth_status === 'UNTESTED_NO_PASSPHRASE' &&
                            'Untested (No Passphrase)'}
                        </StatusBadge>
                      </h4>

                      <div className="grid grid-cols-2 gap-4">
                        <MetricCard
                          label="Carrier-Level BER"
                          value={`${(robustnessResult.carrier_ber * 100).toFixed(2)}%`}
                          subtext={`${robustnessResult.carrier_bits_altered} / ${robustnessResult.carrier_bits_total} LSBs altered`}
                        />
                        <MetricCard
                          label="Payload-Level BER"
                          value={`${(robustnessResult.payload_ber * 100).toFixed(2)}%`}
                          subtext={`${robustnessResult.payload_bits_altered} / ${robustnessResult.payload_bits_total} payload bits flipped`}
                        />
                      </div>

                      {/* Explanation note */}
                      <div className="p-3 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] text-xs text-[#64748B] space-y-1">
                        <span className="font-semibold text-[#111827] block">
                          Cryptographic Integrity Guarantee:
                        </span>
                        <p>
                          Spatial 1-LSB steganography is fragile by mathematical design. When channel degradation alters LSB carrier bits, CipherFrame's AES-256-GCM authentication tag automatically rejects corrupt data, preventing any silent corruption or truncated payload leakage.
                        </p>
                      </div>
                    </CardContent>
                  </Card>
                </div>
              ) : (
                <Card className="h-full flex items-center justify-center min-h-[380px]">
                  <CardContent className="p-6 text-center">
                    <EmptyState
                      icon={<Activity className="w-10 h-10 text-[#94A3B8]" />}
                      title="Channel Distortion Simulator"
                      description="Upload a stego image on the left, choose a degradation attack (JPEG, Gaussian noise, impulse noise, blur), and execute simulation to observe carrier Bit Error Rates and cryptographic tamper containment."
                    />
                  </CardContent>
                </Card>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SECTION 3: DATASET BENCHMARKS */}
      {activeSection === 'benchmarks' && (
        <div className="space-y-6">
          {/* Header Card */}
          <Card>
            <CardContent className="p-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-[#E2E8F0] pb-4 mb-6">
                <div>
                  <h3 className="text-base font-bold text-[#111827]">
                    Standard Steganalysis Research Datasets
                  </h3>
                  <p className="text-xs text-[#64748B] mt-1">
                    Evaluation status across canonical photographic image datasets: BOSSbase 1.01 and BOWS2.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-[#475569]">Benchmark Status:</span>
                  <StatusBadge
                    variant={
                      datasetData?.benchmark_status === 'Completed' ? 'green' : 'amber'
                    }
                    size="md"
                  >
                    {datasetData?.benchmark_status || 'Pending Genuine Benchmark'}
                  </StatusBadge>
                </div>
              </div>

              {/* 2 Dataset Cards */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* BOSSbase 1.01 */}
                <div className="p-5 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <Database className="w-5 h-5 text-[#0F766E]" />
                      <span className="font-bold text-sm text-[#111827]">BOSSbase 1.01</span>
                    </div>
                    <StatusBadge
                      variant={datasetData?.datasets?.bossbase?.available ? 'green' : 'neutral'}
                      size="sm"
                    >
                      {datasetData?.datasets?.bossbase?.status || 'Dataset Not Available'}
                    </StatusBadge>
                  </div>

                  <div className="space-y-2 text-xs text-[#475569]">
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Genuine Images Found:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bossbase?.image_count ?? 0}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Canonical Dimensions:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bossbase?.dimensions || '512×512 PGM (Standard)'}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Generated Cover/Stego Pairs:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bossbase?.generated_pairs_count ?? 0}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Train / Val / Test Partition:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bossbase?.splits
                          ? `${datasetData.datasets.bossbase.splits.train} / ${datasetData.datasets.bossbase.splits.val} / ${datasetData.datasets.bossbase.splits.test}`
                          : '0 / 0 / 0 (Disjoint)'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* BOWS2 */}
                <div className="p-5 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <Database className="w-5 h-5 text-[#0F766E]" />
                      <span className="font-bold text-sm text-[#111827]">BOWS2</span>
                    </div>
                    <StatusBadge
                      variant={datasetData?.datasets?.bows2?.available ? 'green' : 'neutral'}
                      size="sm"
                    >
                      {datasetData?.datasets?.bows2?.status || 'Dataset Not Available'}
                    </StatusBadge>
                  </div>

                  <div className="space-y-2 text-xs text-[#475569]">
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Genuine Images Found:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bows2?.image_count ?? 0}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Canonical Dimensions:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bows2?.dimensions || '512×512 PGM (Standard)'}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Generated Cover/Stego Pairs:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bows2?.generated_pairs_count ?? 0}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                      <span className="text-[#64748B]">Train / Val / Test Partition:</span>
                      <span className="font-semibold text-[#111827]">
                        {datasetData?.datasets?.bows2?.splits
                          ? `${datasetData.datasets.bows2.splits.train} / ${datasetData.datasets.bows2.splits.val} / ${datasetData.datasets.bows2.splits.test}`
                          : '0 / 0 / 0 (Disjoint)'}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Research Protocol / Colab Reproduction Guide */}
              <div className="mt-6 p-4 rounded-xl bg-[#F0FDFA] border border-[#CCFBF1] space-y-3">
                <div className="flex items-center gap-2 text-[#0F766E]">
                  <FileText className="w-4 h-4" />
                  <span className="text-xs font-bold uppercase tracking-wider">
                    Genuine Research Training Protocol
                  </span>
                </div>
                <p className="text-xs text-[#134E4A] leading-relaxed">
                  In compliance with college major project academic ethics, CipherFrame prohibits fabricating evaluation metrics or synthetic benchmark tables. Full deep-learning training for Xu-Net and Yedroudj-Net on 10,000 photographic images requires dedicated GPU acceleration (Google Colab with T4/A100 GPU or local CUDA workstation).
                </p>
                <div className="text-xs font-mono text-[#0F766E] bg-white p-2.5 rounded border border-[#99F6E4]">
                  python scripts/train_deep_steganalysis.py --model xunet --dataset-dir data/bossbase --epochs 40
                </div>
              </div>

              {/* Deep Learning Benchmarks Details if trained */}
              {dlMetrics?.benchmarks && (
                <div className="mt-6 p-4 rounded-xl bg-white border border-[#E2E8F0] space-y-3">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[#111827]">
                    Trained Deep Steganalysis Performance
                  </h4>
                  <pre className="text-xs font-mono bg-[#F8FAFC] p-3 rounded border border-[#E2E8F0] overflow-x-auto text-[#334155]">
                    {JSON.stringify(dlMetrics.benchmarks, null, 2)}
                  </pre>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* SECTION 4: MODEL STATUS */}
      {activeSection === 'models' && (
        <div className="space-y-6">
          {/* Hardware & System Info Card */}
          <Card>
            <CardContent className="p-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-[#E2E8F0] pb-4 mb-6">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-lg bg-[#F0FDFA] border border-[#CCFBF1] flex items-center justify-center text-[#0F766E]">
                    <Cpu className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-[#111827]">
                      Steganalytic Defense Models Operational Status
                    </h3>
                    <p className="text-xs text-[#64748B]">
                      Active verification status across statistical rich models and deep-learning neural network detectors.
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-[#64748B]">Compute Device:</span>
                  <StatusBadge
                    variant={modelStatusData?.hardware?.cuda_available ? 'green' : 'neutral'}
                    size="md"
                  >
                    {modelStatusData?.hardware?.device_name || 'CPU Host'}
                  </StatusBadge>
                </div>
              </div>

              {/* 4 Model Status Cards Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {modelsList.map((m) => (
                  <div
                    key={m.id}
                    className="p-5 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] space-y-4"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <span className="font-bold text-sm text-[#111827]">{m.name}</span>
                        <p className="text-[11px] text-[#64748B] mt-0.5">{m.architecture}</p>
                      </div>
                      <StatusBadge
                        variant={m.is_trained ? 'green' : 'amber'}
                        size="sm"
                      >
                        {m.status_label}
                      </StatusBadge>
                    </div>

                    <div className="space-y-2 text-xs">
                      <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                        <span className="text-[#64748B]">Architecture Implemented:</span>
                        <span className="font-semibold text-[#10B981] flex items-center gap-1">
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          <span>Implemented</span>
                        </span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                        <span className="text-[#64748B]">Checkpoint Available:</span>
                        <span className="font-semibold text-[#334155]">
                          {m.checkpoint_available ? 'Yes' : 'No'}
                        </span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                        <span className="text-[#64748B]">SHA-256 Checkpoint Integrity:</span>
                        <span className="font-semibold text-[#334155]">
                          {m.checkpoint_verified ? 'Cryptographically Verified' : 'Pending Checkpoint'}
                        </span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                        <span className="text-[#64748B]">Trained on Genuine Dataset:</span>
                        <span className="font-semibold text-[#334155]">
                          {m.is_trained ? 'Trained (BOSSbase/BOWS2)' : 'Pending Genuine Training'}
                        </span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-[#E2E8F0]">
                        <span className="text-[#64748B]">Inference Engine Available:</span>
                        <span className="font-semibold text-[#334155]">
                          {m.inference_available ? 'Active' : 'Locked (Pending Weights)'}
                        </span>
                      </div>
                      <div className="flex justify-between py-1">
                        <span className="text-[#64748B]">Target Compute Device:</span>
                        <span className="font-semibold text-[#334155]">
                          {m.compute_device}
                        </span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
};
