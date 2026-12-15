import React, { useCallback, useEffect, useId, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronRight,
  Cpu,
  Film,
  HardDrive,
  Info,
  MessageSquareText,
  Mic,
  RefreshCw,
  RotateCcw,
  Save,
} from 'lucide-react';
import {
  GPUDeviceInfo,
  HardwareInventory,
  RuntimePipelineSettings,
  SettingsResponse,
  STTExecutionPlan,
} from '../types';

interface SettingsPageProps {
  onBack: () => void;
}

const WHISPER_ESTIMATED_VRAM_MB: Record<string, Record<string, number>> = {
  'tiny.en': { int8: 320, float16: 450, int8_float32: 480, float32: 650 },
  'base.en': { int8: 450, float16: 650, int8_float32: 700, float32: 950 },
  'small.en': { int8: 950, float16: 1400, int8_float32: 1500, float32: 2200 },
  'medium.en': { int8: 1800, float16: 3100, int8_float32: 3300, float32: 5200 },
  'large-v3-turbo': { int8: 1550, float16: 2500, int8_float32: 2700, float32: 4500 },
  'large-v3': { int8: 2850, float16: 4800, int8_float32: 5100, float32: 8200 },
};

const WHISPER_MODEL_GUIDE: Array<{
  model: string;
  fp16: string;
  int8: string;
  fp32: string;
  speed: string;
  recall: string;
}> = [
  {
    model: 'tiny.en',
    fp16: '~0.45 GB',
    int8: '~0.32 GB',
    fp32: '~0.65 GB',
    speed: '~16×',
    recall: 'Minimal recall; fits < 2 GB GPUs; misses overlapping dialogue.',
  },
  {
    model: 'base.en',
    fp16: '~0.65 GB',
    int8: '~0.45 GB',
    fp32: '~0.95 GB',
    speed: '~10×',
    recall: 'Balanced CPU default; adequate for clear single-speaker voice.',
  },
  {
    model: 'small.en',
    fp16: '~1.4 GB',
    int8: '~0.95 GB',
    fp32: '~2.2 GB',
    speed: '~6×',
    recall: 'Strong upgrade for 2–4 GB GPUs; solid banter & callout matching.',
  },
  {
    model: 'medium.en',
    fp16: '~3.1 GB',
    int8: '~1.8 GB',
    fp32: '~5.2 GB',
    speed: '~2.5×',
    recall: 'High accuracy on quiet speech; slower than large-v3-turbo.',
  },
  {
    model: 'large-v3-turbo',
    fp16: '~2.5 GB',
    int8: '~1.55 GB',
    fp32: '~4.5 GB',
    speed: '~4×',
    recall: 'Near large-v3 recall at ~4× speed; optimal for 4–8 GB GPUs.',
  },
  {
    model: 'large-v3',
    fp16: '~4.8 GB',
    int8: '~2.85 GB',
    fp32: '~8.2 GB',
    speed: '1×',
    recall: 'Maximum fidelity on overlapping multi-POV speech & game jargon.',
  },
];

const MANUAL_WHISPER_MODELS = [
  'tiny.en',
  'base.en',
  'small.en',
  'medium.en',
  'large-v3-turbo',
  'large-v3',
];

const LANGUAGE_OPTIONS = [
  { value: 'en', label: 'en (English — skips per-segment detection)' },
  { value: 'auto', label: 'auto (Detect language per file)' },
  { value: 'es', label: 'es (Spanish)' },
  { value: 'fr', label: 'fr (French)' },
  { value: 'de', label: 'de (German)' },
  { value: 'pt', label: 'pt (Portuguese)' },
  { value: 'ja', label: 'ja (Japanese)' },
  { value: 'ko', label: 'ko (Korean)' },
  { value: 'zh', label: 'zh (Chinese)' },
];

function formatGb(mb: number): string {
  if (!mb || mb <= 0) return '0.0';
  return (mb / 1024).toFixed(1);
}

function formatSettingVal(val: unknown): string {
  if (val === null || val === undefined) return 'auto';
  if (typeof val === 'boolean') return val ? 'ON' : 'OFF';
  return String(val);
}

function selectGpuForDraft(
  hardware: HardwareInventory | undefined,
  requestedIndex: number | null
): GPUDeviceInfo | null {
  if (!hardware || hardware.gpus.length === 0) return null;
  if (requestedIndex !== null) {
    const exact = hardware.gpus.find((g) => g.index === requestedIndex);
    if (exact) return exact;
  }
  if (hardware.default_gpu_index !== null) {
    const def = hardware.gpus.find((g) => g.index === hardware.default_gpu_index);
    if (def) return def;
  }
  return hardware.gpus[0];
}

function resolveClientSttPreview(
  draft: RuntimePipelineSettings,
  hardware: HardwareInventory | undefined
): STTExecutionPlan {
  const req = (draft.stt_model_size || 'best').trim();
  if (!draft.gpu_enabled || !hardware?.cuda_available || hardware.gpus.length === 0) {
    const model = req.toLowerCase() === 'best' ? 'base.en' : req;
    return {
      device: 'cpu',
      device_index: 0,
      compute_type: 'int8',
      model_size: model,
      estimated_vram_mb: 0,
      reason: !draft.gpu_enabled
        ? 'GPU acceleration disabled; running on CPU with int8.'
        : 'No CUDA GPU detected; falling back to CPU with int8.',
      vram_warning: null,
    };
  }

  const gpu = selectGpuForDraft(hardware, draft.gpu_device_index)!;
  const compute = gpu.recommended_whisper_compute_type;
  let resolved = req;
  if (req.toLowerCase() === 'best') {
    const vram = gpu.vram_total_mb;
    if (vram <= 0) {
      resolved = 'small.en';
    } else if (vram < 2048) {
      resolved = 'tiny.en';
    } else if (vram < 4096) {
      resolved = compute === 'float32' ? 'base.en' : 'small.en';
    } else if (vram < 8192) {
      resolved = compute === 'float32' ? 'small.en' : 'large-v3-turbo';
    } else {
      resolved = compute === 'float32' && vram < 12288 ? 'medium.en' : 'large-v3';
    }
  }

  const table = WHISPER_ESTIMATED_VRAM_MB[resolved.toLowerCase()];
  const estVram = table ? table[compute] ?? table.float16 ?? 1500 : 1500;
  let warning: string | null = null;
  if (gpu.vram_total_mb > 0 && estVram > Math.floor(gpu.vram_total_mb * 0.85)) {
    warning = `Model '${resolved}' (${compute}) estimates ~${estVram} MB VRAM, exceeding 85% of ${gpu.name} (${gpu.vram_total_mb} MB).`;
  }

  return {
    device: 'cuda',
    device_index: gpu.index,
    compute_type: compute,
    model_size: resolved,
    estimated_vram_mb: estVram,
    reason: `Selected GPU ${gpu.index} (${gpu.name}, ${gpu.vram_total_mb} MB VRAM) with ${compute} precision.`,
    vram_warning: warning,
  };
}

function CapabilityPill({
  label,
  active,
  detail,
}: {
  label: string;
  active: boolean;
  detail?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
        active
          ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
          : 'bg-zinc-900 text-zinc-400 border-zinc-800'
      }`}
    >
      <span
        className={`w-1.5 h-1.5 rounded-full ${active ? 'bg-emerald-400' : 'bg-zinc-600'}`}
        aria-hidden="true"
      />
      <span>{label}</span>
      {detail && <span className="text-zinc-400 font-mono text-2xs">({detail})</span>}
    </span>
  );
}

interface SettingFieldCardProps {
  inputId: string;
  label: string;
  currentValue: unknown;
  defaultValue: unknown;
  description: string;
  impact: string;
  children: React.ReactNode;
  footer?: React.ReactNode;
}

const SettingFieldCard: React.FC<SettingFieldCardProps> = ({
  inputId,
  label,
  currentValue,
  defaultValue,
  description,
  impact,
  children,
  footer,
}) => {
  const isDefault = formatSettingVal(currentValue) === formatSettingVal(defaultValue);
  return (
    <div className="rounded-xl border border-zinc-800/80 bg-zinc-950/60 p-4 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label htmlFor={inputId} className="text-xs font-semibold text-zinc-100">
          {label}
        </label>
        <div className="flex items-center gap-1.5 text-2xs font-mono">
          <span className="px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-zinc-200">
            {formatSettingVal(currentValue)}
          </span>
          <span
            className={`px-1.5 py-0.5 rounded border ${
              isDefault
                ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                : 'bg-amber-500/10 text-amber-300 border-amber-500/30'
            }`}
          >
            {isDefault ? 'Default' : `Default: ${formatSettingVal(defaultValue)}`}
          </span>
        </div>
      </div>

      <div>{children}</div>

      <p className="text-2xs text-zinc-400 leading-relaxed">{description}</p>
      <p className="text-2xs text-zinc-300 leading-relaxed">
        <span className="font-semibold text-zinc-200">Ingestion impact:</span> {impact}
      </p>
      {footer}
    </div>
  );
};

export const SettingsPage: React.FC<SettingsPageProps> = ({ onBack }) => {
  const formHeadingId = useId();
  const gpuSwitchId = useId();
  const gpuSelectId = useId();
  const gpuHelpId = useId();

  const [data, setData] = useState<SettingsResponse | null>(null);
  const [draft, setDraft] = useState<RuntimePipelineSettings | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [refreshingHw, setRefreshingHw] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [statusMessage, setStatusMessage] = useState<{
    kind: 'success' | 'error';
    text: string;
  } | null>(null);

  const loadSettings = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/settings');
      if (!res.ok) {
        throw new Error(`Failed to load settings (${res.status}).`);
      }
      const payload: SettingsResponse = await res.json();
      setData(payload);
      setDraft(payload.values);
    } catch (err) {
      setStatusMessage({
        kind: 'error',
        text: err instanceof Error ? err.message : 'Unable to load runtime settings.',
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSettings();
  }, [loadSettings]);

  const isDirty = useMemo(() => {
    if (!data || !draft) return false;
    return JSON.stringify(data.values) !== JSON.stringify(draft);
  }, [data, draft]);

  const updateField = <K extends keyof RuntimePipelineSettings>(
    key: K,
    value: RuntimePipelineSettings[K]
  ) => {
    setStatusMessage(null);
    setDraft((prev) => (prev ? { ...prev, [key]: value } : prev));
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!draft || !data) return;
    setSaving(true);
    setStatusMessage(null);
    try {
      const res = await fetch('/api/settings', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(draft),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(body?.detail || `Failed to save settings (${res.status}).`);
      }
      const updated = body as SettingsResponse;
      setData(updated);
      setDraft(updated.values);
      setStatusMessage({
        kind: 'success',
        text: 'Settings saved to runtime config.',
      });
    } catch (err) {
      setStatusMessage({
        kind: 'error',
        text: err instanceof Error ? err.message : 'Failed to save settings.',
      });
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setResetting(true);
    setStatusMessage(null);
    try {
      const res = await fetch('/api/settings/reset', { method: 'POST' });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(body?.detail || `Failed to reset settings (${res.status}).`);
      }
      const updated = body as SettingsResponse;
      setData(updated);
      setDraft(updated.values);
      setStatusMessage({
        kind: 'success',
        text: 'Runtime overrides cleared back to environment defaults.',
      });
    } catch (err) {
      setStatusMessage({
        kind: 'error',
        text: err instanceof Error ? err.message : 'Failed to reset settings.',
      });
    } finally {
      setResetting(false);
    }
  };

  const handleRefreshHardware = async () => {
    setRefreshingHw(true);
    setStatusMessage(null);
    try {
      const res = await fetch('/api/settings/hardware/refresh', { method: 'POST' });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(body?.detail || `Hardware probe failed (${res.status}).`);
      }
      const updated = body as SettingsResponse;
      setData(updated);
      setStatusMessage({
        kind: 'success',
        text: `Hardware inventory refreshed (${updated.hardware.host_source} probe).`,
      });
    } catch (err) {
      setStatusMessage({
        kind: 'error',
        text: err instanceof Error ? err.message : 'Hardware refresh failed.',
      });
    } finally {
      setRefreshingHw(false);
    }
  };

  const hardware = data?.hardware;
  const defaults = data?.defaults;

  const selectedGpu = useMemo(
    () => (draft ? selectGpuForDraft(hardware, draft.gpu_device_index) : null),
    [hardware, draft]
  );

  const sttPreview = useMemo(() => {
    if (!draft) return null;
    return resolveClientSttPreview(draft, hardware);
  }, [draft, hardware]);

  const bestAutoLabel = useMemo(() => {
    if (!sttPreview) return 'Best (Auto by VRAM)';
    const hostLabel = sttPreview.device === 'cuda' ? `GPU ${sttPreview.device_index}` : 'CPU';
    return `Best (Auto — resolves to: ${sttPreview.model_size} · ${sttPreview.compute_type} on ${hostLabel})`;
  }, [sttPreview]);

  const cudaWhisperActive = Boolean(draft?.gpu_enabled && hardware?.cuda_available);
  const onnxCudaActive = Boolean(draft?.gpu_enabled && hardware?.onnx_cuda_available);
  const nvencDeviceActive = Boolean(
    draft?.gpu_enabled &&
      (selectedGpu ? selectedGpu.nvenc_supported : hardware?.available_encoders.includes('h264_nvenc'))
  );
  const videotoolboxActive = Boolean(hardware?.videotoolbox_available);

  return (
    <div className="max-w-5xl mx-auto w-full py-6 space-y-6">
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onBack}
            className="px-3 py-1.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-zinc-200 border border-zinc-800 text-xs font-medium inline-flex items-center gap-1.5 transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back</span>
          </button>
          <div>
            <h1 id={formHeadingId} className="text-xl font-bold tracking-tight text-white">
              Hardware &amp; Pipeline Settings
            </h1>
            <p className="text-xs text-zinc-400">
              Configure GPU acceleration, VRAM-aware Whisper STT, Chat OCR, Scene Detection, and HLS storage.
            </p>
          </div>
        </div>
      </div>

      {/* Persistence Info Banner */}
      <div className="rounded-xl border border-sky-500/30 bg-sky-500/10 px-4 py-3 flex items-start gap-3 text-xs text-sky-200">
        <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
        <p>
          Settings save to runtime config and apply to newly ingested or reprocessed videos. Existing
          artifacts are untouched until reprocessed.
        </p>
      </div>

      {loading || !draft || !data || !defaults ? (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-8 text-center text-sm text-zinc-400">
          Loading hardware inventory and runtime configuration...
        </div>
      ) : (
        <form aria-labelledby={formHeadingId} onSubmit={handleSave} className="space-y-6">
          {/* GPU Acceleration Card */}
          <fieldset className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-4">
            <legend className="px-2 text-sm font-semibold text-white inline-flex items-center gap-2">
              <Cpu className="w-4 h-4 text-emerald-400" />
              <span>GPU Acceleration</span>
            </legend>

            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <input
                  id={gpuSwitchId}
                  name="gpu_enabled"
                  type="checkbox"
                  role="switch"
                  checked={draft.gpu_enabled}
                  onChange={(e) => updateField('gpu_enabled', e.target.checked)}
                  className="auto-solo-switch w-4 h-4"
                  {...({ switch: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                />
                <label htmlFor={gpuSwitchId} className="text-sm font-medium text-zinc-100 cursor-pointer">
                  Enable GPU Acceleration
                </label>
                <span className="text-2xs font-mono px-1.5 py-0.5 rounded bg-zinc-950 border border-zinc-800 text-zinc-400">
                  Default: {formatSettingVal(defaults.gpu_enabled)}
                </span>
              </div>

              <button
                type="button"
                onClick={handleRefreshHardware}
                disabled={refreshingHw}
                className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-50 text-zinc-100 border border-zinc-700 text-xs font-medium inline-flex items-center gap-1.5 transition-colors"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${refreshingHw ? 'animate-spin' : ''}`} />
                <span>{refreshingHw ? 'Probing...' : 'Refresh Hardware'}</span>
              </button>
            </div>

            {/* Capability Pills */}
            <div className="flex flex-wrap items-center gap-2">
              <CapabilityPill
                label="CUDA (Whisper)"
                active={cudaWhisperActive}
                detail={
                  cudaWhisperActive && sttPreview
                    ? `${sttPreview.compute_type} · GPU ${sttPreview.device_index}`
                    : 'CPU int8'
                }
              />
              <CapabilityPill
                label="ONNX CUDA (OCR)"
                active={onnxCudaActive}
                detail={onnxCudaActive ? 'CUDAExecutionProvider' : 'CPUExecutionProvider'}
              />
              <CapabilityPill
                label="NVENC / VideoToolbox (HLS)"
                active={nvencDeviceActive || videotoolboxActive}
                detail={
                  nvencDeviceActive
                    ? `h264_nvenc (GPU ${selectedGpu?.index ?? 0})`
                    : videotoolboxActive
                    ? 'h264_videotoolbox'
                    : 'libx264'
                }
              />
            </div>

            {/* GPU Selector or Informational Empty State */}
            {hardware && hardware.gpus.length > 0 ? (
              <div className="space-y-2">
                <label htmlFor={gpuSelectId} className="block text-xs font-medium text-zinc-300">
                  Target NVIDIA GPU
                </label>
                <select
                  id={gpuSelectId}
                  name="gpu_device_index"
                  value={draft.gpu_device_index === null ? '' : String(draft.gpu_device_index)}
                  disabled={!draft.gpu_enabled}
                  onChange={(e) =>
                    updateField(
                      'gpu_device_index',
                      e.target.value === '' ? null : Number(e.target.value)
                    )
                  }
                  aria-describedby={gpuHelpId}
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 disabled:opacity-50 focus:outline-none focus:border-emerald-500"
                >
                  <option value="">
                    Auto (Best Available GPU
                    {hardware.default_gpu_index !== null ? ` — GPU ${hardware.default_gpu_index}` : ''})
                  </option>
                  {hardware.gpus.map((g) => (
                    <option key={g.index} value={String(g.index)}>
                      GPU {g.index} · {g.name} · {formatGb(g.vram_total_mb)} GB VRAM (
                      {formatGb(g.vram_free_mb)} GB free) · SM {g.compute_capability ?? 'N/A'} (
                      {g.recommended_whisper_compute_type}) ·{' '}
                      {g.nvenc_supported ? 'NVENC' : 'Compute-only (No NVENC)'}
                    </option>
                  ))}
                </select>
                <div id={gpuHelpId} className="flex flex-wrap items-center gap-2 text-2xs text-zinc-400">
                  <span>
                    Probed from <code className="text-zinc-300">{hardware.host_source}</code>.
                  </span>
                  {selectedGpu && (
                    <span
                      className={`px-1.5 py-0.5 rounded border font-mono ${
                        selectedGpu.nvenc_supported
                          ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                          : 'bg-amber-500/10 text-amber-300 border-amber-500/30'
                      }`}
                    >
                      {selectedGpu.nvenc_supported
                        ? `GPU ${selectedGpu.index}: NVENC Ready`
                        : `GPU ${selectedGpu.index}: Compute-Only (HLS uses libx264)`}
                    </span>
                  )}
                </div>
              </div>
            ) : (
              <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 px-3.5 py-2.5 text-xs text-zinc-300 space-y-1">
                <p className="font-medium text-zinc-200">No NVIDIA CUDA GPU detected on worker.</p>
                <p className="text-zinc-400">
                  Active fallback: Whisper STT runs on <span className="font-mono text-zinc-200">CPU (int8)</span>,
                  RapidOCR runs on <span className="font-mono text-zinc-200">CPUExecutionProvider</span>, and HLS
                  transcoding uses{' '}
                  <span className="font-mono text-zinc-200">
                    {videotoolboxActive ? 'h264_videotoolbox (Apple Silicon)' : 'libx264'}
                  </span>
                  .
                </p>
              </div>
            )}
          </fieldset>

          {/* Collapsible Ingestion Configuration Sections */}
          <section aria-label="Pipeline Ingestion Configuration" className="space-y-4">
            {/* Group A: Speech-to-Text (Whisper) */}
            <details open className="settings-group rounded-xl border border-zinc-800 bg-zinc-900/50 group">
              <summary className="px-5 py-4 flex items-center justify-between cursor-pointer select-none">
                <span className="inline-flex items-center gap-2.5 text-sm font-semibold text-white">
                  <ChevronRight className="w-4 h-4 text-zinc-400 transition-transform group-open:rotate-90" />
                  <Mic className="w-4 h-4 text-emerald-400" />
                  <span>Group A — Speech-to-Text (Whisper)</span>
                </span>
                <span className="text-2xs font-mono text-zinc-400">
                  {draft.pipeline_skip_stt ? 'Skipped (OCR-only)' : `${sttPreview?.model_size ?? draft.stt_model_size} · beam ${draft.stt_beam_size}`}
                </span>
              </summary>

              <div className="px-5 pb-5 pt-1 space-y-4 border-t border-zinc-800/70">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-3">
                  <SettingFieldCard
                    inputId="stt_model_size"
                    label="Whisper Model Size"
                    currentValue={draft.stt_model_size}
                    defaultValue={defaults.stt_model_size}
                    description="Sets Whisper model capacity. Larger models improve lexical dialogue recall on overlapping voices and Minecraft jargon."
                    impact="Accuracy vs. VRAM & runtime; once a spoken phrase matches, GCC-PHAT still locks final acoustic sync to ~1 ms."
                    footer={
                      sttPreview && (
                        <div className="space-y-2 pt-1">
                          <p className="text-2xs text-emerald-300/90 font-mono">
                            Resolved target: {sttPreview.model_size} ({sttPreview.device}
                            {sttPreview.device === 'cuda' ? `:${sttPreview.device_index}` : ''} ·{' '}
                            {sttPreview.compute_type}
                            {sttPreview.estimated_vram_mb > 0 ? ` · ~${sttPreview.estimated_vram_mb} MB VRAM` : ''})
                          </p>
                          {sttPreview.vram_warning && (
                            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 flex items-start gap-2 text-2xs text-amber-200">
                              <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                              <span>{sttPreview.vram_warning}</span>
                            </div>
                          )}
                        </div>
                      )
                    }
                  >
                    <select
                      id="stt_model_size"
                      name="stt_model_size"
                      value={draft.stt_model_size}
                      onChange={(e) => updateField('stt_model_size', e.target.value)}
                      className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                    >
                      <option value="best">{bestAutoLabel}</option>
                      {MANUAL_WHISPER_MODELS.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </SettingFieldCard>

                  <SettingFieldCard
                    inputId="stt_beam_size"
                    label="Beam Size (1–5)"
                    currentValue={draft.stt_beam_size}
                    defaultValue={defaults.stt_beam_size}
                    description="Beam search width during Whisper decoding. 1 uses greedy decoding; 3–5 explores multiple token hypotheses."
                    impact="Speed vs. Accuracy; 1 is fastest on CPU, while 3–5 improves fast banter recall on GPU at modest extra latency."
                  >
                    <div className="flex items-center gap-3">
                      <input
                        id="stt_beam_size"
                        name="stt_beam_size"
                        type="range"
                        min={1}
                        max={5}
                        step={1}
                        value={draft.stt_beam_size}
                        onChange={(e) => updateField('stt_beam_size', Number(e.target.value))}
                        className="flex-1 accent-emerald-500 cursor-pointer"
                      />
                      <span className="w-6 text-center text-xs font-mono text-zinc-200">
                        {draft.stt_beam_size}
                      </span>
                    </div>
                  </SettingFieldCard>

                  <SettingFieldCard
                    inputId="stt_language"
                    label="Spoken Language"
                    currentValue={draft.stt_language ?? 'auto'}
                    defaultValue={defaults.stt_language ?? 'auto'}
                    description="Fixing 'en' skips per-segment language detection and prevents non-English hallucinations on game SFX."
                    impact="Speed & Accuracy; keep 'en' for English SMP sessions or switch to 'auto' for multilingual/non-English creators."
                  >
                    <select
                      id="stt_language"
                      name="stt_language"
                      value={draft.stt_language ?? 'auto'}
                      onChange={(e) =>
                        updateField('stt_language', e.target.value === 'auto' ? null : e.target.value)
                      }
                      className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                    >
                      {LANGUAGE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </SettingFieldCard>

                  <SettingFieldCard
                    inputId="pipeline_skip_stt"
                    label="Skip Whisper STT (OCR-Only Sync)"
                    currentValue={draft.pipeline_skip_stt}
                    defaultValue={defaults.pipeline_skip_stt}
                    description="Skips 16 kHz WAV extraction and Whisper transcription entirely, relying solely on chat/event OCR anchors."
                    impact="Much faster ingestion and zero STT VRAM, but disables spoken-dialogue anchoring and acoustic continuation during quiet chat periods."
                  >
                    <div className="flex items-center gap-2.5 py-1">
                      <input
                        id="pipeline_skip_stt"
                        name="pipeline_skip_stt"
                        type="checkbox"
                        role="switch"
                        checked={draft.pipeline_skip_stt}
                        onChange={(e) => updateField('pipeline_skip_stt', e.target.checked)}
                        className="auto-solo-switch w-4 h-4"
                        {...({ switch: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                      />
                      <span className="text-xs text-zinc-300">
                        {draft.pipeline_skip_stt ? 'Enabled (Skip STT)' : 'Disabled (Run Whisper STT)'}
                      </span>
                    </div>
                  </SettingFieldCard>
                </div>

                {/* Phase 3.2 VRAM Compatibility Reference Table */}
                <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-xs font-semibold text-zinc-100">
                      Whisper Model VRAM Compatibility Reference
                    </h3>
                    <span className="text-2xs text-zinc-400">
                      Includes CUDA context, VAD, and beam-search headroom
                    </span>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-2xs">
                      <thead>
                        <tr className="border-b border-zinc-800 text-zinc-400">
                          <th className="py-1.5 pr-3 font-medium">Model</th>
                          <th className="py-1.5 pr-3 font-medium">FP16 VRAM</th>
                          <th className="py-1.5 pr-3 font-medium">INT8 VRAM</th>
                          <th className="py-1.5 pr-3 font-medium">FP32 VRAM</th>
                          <th className="py-1.5 pr-3 font-medium">Rel. Speed</th>
                          <th className="py-1.5 font-medium">Sync Dialogue Recall Impact</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-zinc-800/60 text-zinc-300">
                        {WHISPER_MODEL_GUIDE.map((row) => {
                          const isActive = sttPreview?.model_size === row.model;
                          return (
                            <tr
                              key={row.model}
                              className={isActive ? 'bg-emerald-500/10 text-emerald-200' : ''}
                            >
                              <td className="py-1.5 pr-3 font-mono font-semibold whitespace-nowrap">
                                {row.model}
                              </td>
                              <td className="py-1.5 pr-3 font-mono whitespace-nowrap">{row.fp16}</td>
                              <td className="py-1.5 pr-3 font-mono whitespace-nowrap">{row.int8}</td>
                              <td className="py-1.5 pr-3 font-mono whitespace-nowrap">{row.fp32}</td>
                              <td className="py-1.5 pr-3 font-mono whitespace-nowrap">{row.speed}</td>
                              <td className="py-1.5">{row.recall}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  <p className="text-2xs text-zinc-400 leading-relaxed">
                    Tensor Core GPUs (<span className="font-mono text-zinc-300">SM &gt;= 7.0</span>) automatically
                    use <span className="font-mono text-zinc-300">FP16</span>, Pascal GPUs (
                    <span className="font-mono text-zinc-300">SM 6.x</span>) automatically use{' '}
                    <span className="font-mono text-zinc-300">INT8</span> (DP4A), and older GPUs fall back to{' '}
                    <span className="font-mono text-zinc-300">FP32</span> — all handled automatically without manual tuning.
                  </p>
                </div>
              </div>
            </details>

            {/* Group B: Chat OCR Extraction */}
            <details open className="settings-group rounded-xl border border-zinc-800 bg-zinc-900/50 group">
              <summary className="px-5 py-4 flex items-center justify-between cursor-pointer select-none">
                <span className="inline-flex items-center gap-2.5 text-sm font-semibold text-white">
                  <ChevronRight className="w-4 h-4 text-zinc-400 transition-transform group-open:rotate-90" />
                  <MessageSquareText className="w-4 h-4 text-sky-400" />
                  <span>Group B — Chat OCR Extraction</span>
                </span>
                <span className="text-2xs font-mono text-zinc-400">
                  {draft.ocr_engine} · {draft.ocr_sample_fps} fps · cooldown {draft.ocr_cooldown_seconds}s
                </span>
              </summary>

              <div className="px-5 pb-5 pt-3 border-t border-zinc-800/70 grid grid-cols-1 md:grid-cols-2 gap-4">
                <SettingFieldCard
                  inputId="ocr_engine"
                  label="OCR Engine"
                  currentValue={draft.ocr_engine}
                  defaultValue={defaults.ocr_engine}
                  description="'auto' selects RapidOCR (PP-OCRv4 ONNX) with automatic EasyOCR fallback."
                  impact="RapidOCR is ~3–5× faster and uses far less VRAM; EasyOCR is primarily for fallback or comparison."
                >
                  <select
                    id="ocr_engine"
                    name="ocr_engine"
                    value={draft.ocr_engine}
                    onChange={(e) =>
                      updateField('ocr_engine', e.target.value as RuntimePipelineSettings['ocr_engine'])
                    }
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value="auto">auto (RapidOCR + EasyOCR fallback)</option>
                    <option value="rapidocr">rapidocr</option>
                    <option value="easyocr">easyocr</option>
                  </select>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="ocr_sample_fps"
                  label="Chat Sample Rate (FPS)"
                  currentValue={draft.ocr_sample_fps}
                  defaultValue={defaults.ocr_sample_fps}
                  description="Sampling rate across the bottom-left chat quadrant."
                  impact="Higher FPS tightens raw chat arrival timestamps and catches brief messages, scaling OCR scan time linearly (cheap on GPU, heavier on CPU)."
                >
                  <div className="flex items-center gap-3">
                    <input
                      id="ocr_sample_fps"
                      name="ocr_sample_fps"
                      type="range"
                      min={0.5}
                      max={5.0}
                      step={0.5}
                      value={draft.ocr_sample_fps}
                      onChange={(e) => updateField('ocr_sample_fps', Number(e.target.value))}
                      className="flex-1 accent-emerald-500 cursor-pointer"
                    />
                    <span className="w-10 text-right text-xs font-mono text-zinc-200">
                      {draft.ocr_sample_fps.toFixed(1)}
                    </span>
                  </div>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="ocr_upscale_factor"
                  label="Glyph Upscale Factor"
                  currentValue={draft.ocr_upscale_factor}
                  defaultValue={defaults.ocr_upscale_factor}
                  description="Bitmap glyph upscaling before OCR. 'auto' targets ~22 px glyph height per creator HUD scale."
                  impact="Higher manual factors sharpen tiny GUI scales at extra per-frame compute and memory cost."
                >
                  <select
                    id="ocr_upscale_factor"
                    name="ocr_upscale_factor"
                    value={String(draft.ocr_upscale_factor)}
                    onChange={(e) =>
                      updateField(
                        'ocr_upscale_factor',
                        e.target.value === 'auto' ? 'auto' : Number(e.target.value)
                      )
                    }
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value="auto">auto (~22 px target glyph height)</option>
                    <option value="1">1.0×</option>
                    <option value="1.5">1.5×</option>
                    <option value="2">2.0×</option>
                    <option value="2.5">2.5×</option>
                  </select>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="ocr_cooldown_seconds"
                  label="Duplicate Cooldown Window (Seconds)"
                  currentValue={draft.ocr_cooldown_seconds}
                  defaultValue={defaults.ocr_cooldown_seconds}
                  description="Deduplication window suppressing repeated reads of static chat lines remaining on screen."
                  impact="Lower (2–5s) catches rapid identical messages; higher (9–20s) reduces duplicate anchor noise."
                >
                  <input
                    id="ocr_cooldown_seconds"
                    name="ocr_cooldown_seconds"
                    type="number"
                    min={2}
                    max={20}
                    step={0.5}
                    value={draft.ocr_cooldown_seconds}
                    onChange={(e) => updateField('ocr_cooldown_seconds', Number(e.target.value) || 9.0)}
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  />
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="ocr_dynamic_region_snap"
                  label="Dynamic HUD Region Snap"
                  currentValue={draft.ocr_dynamic_region_snap}
                  defaultValue={defaults.ocr_dynamic_region_snap}
                  description="Probes 24 scout frames to snap the OCR crop box to each creator's Minecraft GUI scale."
                  impact="Improves text sharpness and throughput; disable only if custom stream overlays confuse auto-bounds."
                >
                  <div className="flex items-center gap-2.5 py-1">
                    <input
                      id="ocr_dynamic_region_snap"
                      name="ocr_dynamic_region_snap"
                      type="checkbox"
                      role="switch"
                      checked={draft.ocr_dynamic_region_snap}
                      onChange={(e) => updateField('ocr_dynamic_region_snap', e.target.checked)}
                      className="auto-solo-switch w-4 h-4"
                      {...({ switch: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                    />
                    <span className="text-xs text-zinc-300">
                      {draft.ocr_dynamic_region_snap ? 'Enabled' : 'Disabled'}
                    </span>
                  </div>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="ocr_color_gate_enabled"
                  label="Chat Color & Shadow Gate"
                  currentValue={draft.ocr_color_gate_enabled}
                  defaultValue={defaults.ocr_color_gate_enabled}
                  description="Skips OCR inference on frames without Minecraft chat hues or 4:1 drop-shadow glyph strokes."
                  impact="Speeds up OCR by skipping ~40–60% of empty frames; disable only for heavily modded non-standard chat themes."
                >
                  <div className="flex items-center gap-2.5 py-1">
                    <input
                      id="ocr_color_gate_enabled"
                      name="ocr_color_gate_enabled"
                      type="checkbox"
                      role="switch"
                      checked={draft.ocr_color_gate_enabled}
                      onChange={(e) => updateField('ocr_color_gate_enabled', e.target.checked)}
                      className="auto-solo-switch w-4 h-4"
                      {...({ switch: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                    />
                    <span className="text-xs text-zinc-300">
                      {draft.ocr_color_gate_enabled ? 'Enabled' : 'Disabled'}
                    </span>
                  </div>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="ocr_multiline_merge"
                  label="Multiline Message Merging"
                  currentValue={draft.ocr_multiline_merge}
                  defaultValue={defaults.ocr_multiline_merge}
                  description="Rejoins wrapped 2–3 line chat or advancement announcements into a single anchor event."
                  impact="Accuracy improvement for narrow Minecraft chat boxes with negligible compute overhead."
                >
                  <div className="flex items-center gap-2.5 py-1">
                    <input
                      id="ocr_multiline_merge"
                      name="ocr_multiline_merge"
                      type="checkbox"
                      role="switch"
                      checked={draft.ocr_multiline_merge}
                      onChange={(e) => updateField('ocr_multiline_merge', e.target.checked)}
                      className="auto-solo-switch w-4 h-4"
                      {...({ switch: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                    />
                    <span className="text-xs text-zinc-300">
                      {draft.ocr_multiline_merge ? 'Enabled' : 'Disabled'}
                    </span>
                  </div>
                </SettingFieldCard>
              </div>
            </details>

            {/* Group C: Scene Cut Detection */}
            <details open className="settings-group rounded-xl border border-zinc-800 bg-zinc-900/50 group">
              <summary className="px-5 py-4 flex items-center justify-between cursor-pointer select-none">
                <span className="inline-flex items-center gap-2.5 text-sm font-semibold text-white">
                  <ChevronRight className="w-4 h-4 text-zinc-400 transition-transform group-open:rotate-90" />
                  <Film className="w-4 h-4 text-amber-400" />
                  <span>Group C — Scene Cut Detection</span>
                </span>
                <span className="text-2xs font-mono text-zinc-400">
                  {draft.scene_detector} ·{' '}
                  {draft.scene_detector === 'adaptive'
                    ? `threshold ${draft.scene_adaptive_threshold.toFixed(1)}`
                    : `conf ${draft.scene_transnet_threshold.toFixed(2)}`}{' '}
                  · min {draft.scene_min_length_seconds}s
                </span>
              </summary>

              <div className="px-5 pb-5 pt-3 border-t border-zinc-800/70 grid grid-cols-1 md:grid-cols-2 gap-4">
                <SettingFieldCard
                  inputId="scene_detector"
                  label="Scene Cut Detector"
                  currentValue={draft.scene_detector}
                  defaultValue={defaults.scene_detector}
                  description="Shot and fade boundary detection backend."
                  impact="Auto uses TransNetV2 (neural ONNX model, catches gradual cross-dissolves & fades accurately while ignoring fast pans) with PySceneDetect fallback."
                >
                  <select
                    id="scene_detector"
                    name="scene_detector"
                    value={draft.scene_detector}
                    onChange={(e) =>
                      updateField(
                        'scene_detector',
                        e.target.value as RuntimePipelineSettings['scene_detector']
                      )
                    }
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value="auto">Auto (TransNetV2 ONNX → PySceneDetect fallback)</option>
                    <option value="transnetv2">TransNetV2 Neural (ONNX CUDA/CPU)</option>
                    <option value="adaptive">PySceneDetect Adaptive HSV</option>
                  </select>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="scene_transnet_threshold"
                  label="TransNetV2 Cut Confidence (0.10–0.90)"
                  currentValue={draft.scene_transnet_threshold}
                  defaultValue={defaults.scene_transnet_threshold}
                  description="Minimum probability threshold for TransNetV2 hard cuts and fade transitions."
                  impact="Lower catches subtler fades/dissolves; higher avoids cutting on rapid lighting or Nether portal flashes."
                >
                  <div className="flex items-center gap-3">
                    <input
                      id="scene_transnet_threshold"
                      name="scene_transnet_threshold"
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={draft.scene_transnet_threshold}
                      onChange={(e) =>
                        updateField('scene_transnet_threshold', Number(e.target.value))
                      }
                      className="flex-1 accent-emerald-500 cursor-pointer"
                    />
                    <span className="w-10 text-right text-xs font-mono text-zinc-200">
                      {draft.scene_transnet_threshold.toFixed(2)}
                    </span>
                  </div>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="scene_adaptive_threshold"
                  label="Adaptive Cut Threshold (2.0–6.0)"
                  currentValue={draft.scene_adaptive_threshold}
                  defaultValue={defaults.scene_adaptive_threshold}
                  description="Cut and cross-fade sensitivity for PySceneDetect."
                  impact="Lower detects subtle edits (risking false cuts on fast camera pans); higher ignores minor transitions (risking drift across unsplit edits)."
                >
                  <div className="flex items-center gap-3">
                    <input
                      id="scene_adaptive_threshold"
                      name="scene_adaptive_threshold"
                      type="range"
                      min={2.0}
                      max={6.0}
                      step={0.1}
                      value={draft.scene_adaptive_threshold}
                      onChange={(e) => updateField('scene_adaptive_threshold', Number(e.target.value))}
                      className="flex-1 accent-emerald-500 cursor-pointer"
                    />
                    <span className="w-10 text-right text-xs font-mono text-zinc-200">
                      {draft.scene_adaptive_threshold.toFixed(1)}
                    </span>
                  </div>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="scene_min_length_seconds"
                  label="Minimum Scene Length (Seconds)"
                  currentValue={draft.scene_min_length_seconds}
                  defaultValue={defaults.scene_min_length_seconds}
                  description="Minimum gap enforced between editorial cuts (1.0–15.0s)."
                  impact="Prevents rapid flashes or montages from over-fragmenting timeline segments."
                >
                  <input
                    id="scene_min_length_seconds"
                    name="scene_min_length_seconds"
                    type="number"
                    min={1.0}
                    max={15.0}
                    step={0.5}
                    value={draft.scene_min_length_seconds}
                    onChange={(e) => updateField('scene_min_length_seconds', Number(e.target.value) || 4.0)}
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  />
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="scene_frame_skip"
                  label="Frame Skip (0–4)"
                  currentValue={draft.scene_frame_skip}
                  defaultValue={defaults.scene_frame_skip}
                  description="Frames skipped during PySceneDetect HSV scanning (1 = sample every 2nd frame)."
                  impact="0 yields frame-exact cuts at ~2× scan time; higher speeds up ingestion with slightly looser cut timestamps."
                >
                  <input
                    id="scene_frame_skip"
                    name="scene_frame_skip"
                    type="number"
                    min={0}
                    max={4}
                    step={1}
                    value={draft.scene_frame_skip}
                    onChange={(e) => updateField('scene_frame_skip', Math.max(0, Math.min(4, Number(e.target.value))))}
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  />
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="scene_downscale_factor"
                  label="Spatial Downscale Factor"
                  currentValue={draft.scene_downscale_factor}
                  defaultValue={defaults.scene_downscale_factor}
                  description="Spatial downscale applied before HSV frame differencing."
                  impact="2 balances scan speed and fade accuracy; 1 is slower with minimal accuracy gain on 1080p footage."
                >
                  <select
                    id="scene_downscale_factor"
                    name="scene_downscale_factor"
                    value={draft.scene_downscale_factor}
                    onChange={(e) => updateField('scene_downscale_factor', Number(e.target.value))}
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value={1}>1× (Full resolution)</option>
                    <option value={2}>2× (Balanced default)</option>
                    <option value={3}>3×</option>
                    <option value={4}>4× (Fastest scan)</option>
                  </select>
                </SettingFieldCard>
              </div>
            </details>

            {/* Group D: HLS Transcoding & Storage */}
            <details open className="settings-group rounded-xl border border-zinc-800 bg-zinc-900/50 group">
              <summary className="px-5 py-4 flex items-center justify-between cursor-pointer select-none">
                <span className="inline-flex items-center gap-2.5 text-sm font-semibold text-white">
                  <ChevronRight className="w-4 h-4 text-zinc-400 transition-transform group-open:rotate-90" />
                  <HardDrive className="w-4 h-4 text-purple-400" />
                  <span>Group D — HLS Transcoding &amp; Storage</span>
                </span>
                <span className="text-2xs font-mono text-zinc-400">
                  {draft.hls_video_encoder} · {draft.hls_max_height}p · {draft.hls_segment_seconds}s {draft.hls_segment_type}
                </span>
              </summary>

              <div className="px-5 pb-5 pt-3 border-t border-zinc-800/70 grid grid-cols-1 md:grid-cols-2 gap-4">
                <SettingFieldCard
                  inputId="hls_video_encoder"
                  label="HLS Video Encoder"
                  currentValue={draft.hls_video_encoder}
                  defaultValue={defaults.hls_video_encoder}
                  description="'auto' stream-copies compliant H.264 <= max height (instant, lossless) and otherwise selects the fastest working encoder."
                  impact="Hardware encoders (NVENC / VideoToolbox) cut transcode duration dramatically compared to libx264 CPU encoding."
                >
                  <select
                    id="hls_video_encoder"
                    name="hls_video_encoder"
                    value={draft.hls_video_encoder}
                    onChange={(e) =>
                      updateField(
                        'hls_video_encoder',
                        e.target.value as RuntimePipelineSettings['hls_video_encoder']
                      )
                    }
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value="auto">auto (Stream copy or best HW encoder)</option>
                    <option value="h264_nvenc">h264_nvenc (NVIDIA NVENC)</option>
                    <option value="h264_videotoolbox">h264_videotoolbox (Apple Silicon)</option>
                    <option value="libx264">libx264 (CPU software)</option>
                    <option value="copy">copy (Force stream copy)</option>
                  </select>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="hls_max_height"
                  label="HLS Max Height"
                  currentValue={draft.hls_max_height}
                  defaultValue={defaults.hls_max_height}
                  description="Maximum vertical resolution of segmented HLS playback streams."
                  impact="Higher resolution sharpens grid video at increased disk usage and browser decode load across 3–6 simultaneous players."
                >
                  <select
                    id="hls_max_height"
                    name="hls_max_height"
                    value={draft.hls_max_height}
                    onChange={(e) => updateField('hls_max_height', Number(e.target.value))}
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value={480}>480p (Low bandwidth / high POV count)</option>
                    <option value={720}>720p (Recommended balance)</option>
                    <option value={1080}>1080p (Full HD)</option>
                  </select>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="hls_segment_seconds"
                  label="HLS Segment Duration (2–10s)"
                  currentValue={draft.hls_segment_seconds}
                  defaultValue={defaults.hls_segment_seconds}
                  description="Target keyframe and chunk duration for HLS playlists."
                  impact="Shorter (2–4s) makes timeline scrubbing and jump-cut seeks snappier; longer reduces playlist size."
                >
                  <input
                    id="hls_segment_seconds"
                    name="hls_segment_seconds"
                    type="number"
                    min={2}
                    max={10}
                    step={1}
                    value={draft.hls_segment_seconds}
                    onChange={(e) => updateField('hls_segment_seconds', Number(e.target.value) || 4)}
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  />
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="hls_segment_type"
                  label="HLS Segment Container Type"
                  currentValue={draft.hls_segment_type}
                  defaultValue={defaults.hls_segment_type}
                  description="Selects single-file byte-range fragmented MP4 vs. traditional MPEG-TS chunk files."
                  impact="'fmp4' writes a single byte-range file (cleaner filesystem, fewer inodes); 'mpegts' outputs .ts chunks for legacy players."
                >
                  <select
                    id="hls_segment_type"
                    name="hls_segment_type"
                    value={draft.hls_segment_type}
                    onChange={(e) =>
                      updateField(
                        'hls_segment_type',
                        e.target.value as RuntimePipelineSettings['hls_segment_type']
                      )
                    }
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value="fmp4">fmp4 (Single-file byte-range)</option>
                    <option value="mpegts">mpegts (Legacy .ts chunks)</option>
                  </select>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="youtube_download_max_height"
                  label="YouTube Download Max Height"
                  currentValue={draft.youtube_download_max_height}
                  defaultValue={defaults.youtube_download_max_height}
                  description="Maximum vertical resolution downloaded by yt-dlp when importing YouTube URLs."
                  impact="1080p preserves crisp chat glyphs for OCR; 720p saves download bandwidth and disk storage."
                >
                  <select
                    id="youtube_download_max_height"
                    name="youtube_download_max_height"
                    value={draft.youtube_download_max_height}
                    onChange={(e) => updateField('youtube_download_max_height', Number(e.target.value))}
                    className="w-full rounded-lg bg-zinc-900 border border-zinc-700 px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500"
                  >
                    <option value={720}>720p</option>
                    <option value={1080}>1080p (Recommended for crisp chat OCR)</option>
                    <option value={1440}>1440p</option>
                  </select>
                </SettingFieldCard>

                <SettingFieldCard
                  inputId="hls_cleanup_wav_after_pipeline"
                  label="Cleanup Intermediate WAV Post-Pipeline"
                  currentValue={draft.hls_cleanup_wav_after_pipeline}
                  defaultValue={defaults.hls_cleanup_wav_after_pipeline}
                  description="Deletes the intermediate 16 kHz mono WAV (~115 MB/hr) after sync compilation finishes."
                  impact="Disk vs. Re-sync Speed: ON saves disk; OFF keeps the WAV so re-syncing, GCC-PHAT acoustic scans, and Whisper re-STT avoid FFmpeg re-decoding."
                >
                  <div className="flex items-center gap-2.5 py-1">
                    <input
                      id="hls_cleanup_wav_after_pipeline"
                      name="hls_cleanup_wav_after_pipeline"
                      type="checkbox"
                      role="switch"
                      checked={draft.hls_cleanup_wav_after_pipeline}
                      onChange={(e) => updateField('hls_cleanup_wav_after_pipeline', e.target.checked)}
                      className="auto-solo-switch w-4 h-4"
                      {...({ switch: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                    />
                    <span className="text-xs text-zinc-300">
                      {draft.hls_cleanup_wav_after_pipeline ? 'Enabled (Save disk)' : 'Disabled (Retain WAV)'}
                    </span>
                  </div>
                </SettingFieldCard>
              </div>
            </details>
          </section>

          {/* Status Feedback & Form Actions */}
          <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-zinc-800/80">
            <div role="status" aria-live="polite" className="min-h-[1.25rem] text-xs">
              {statusMessage && (
                <span
                  className={`inline-flex items-center gap-1.5 ${
                    statusMessage.kind === 'error' ? 'text-red-400' : 'text-emerald-400'
                  }`}
                >
                  {statusMessage.kind === 'error' ? (
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                  ) : (
                    <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                  )}
                  <span>{statusMessage.text}</span>
                </span>
              )}
            </div>

            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={handleReset}
                disabled={resetting || saving}
                className="px-3.5 py-2 rounded-lg bg-zinc-900 hover:bg-zinc-800 disabled:opacity-50 text-zinc-300 border border-zinc-700 text-xs font-medium inline-flex items-center gap-1.5 transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>{resetting ? 'Resetting...' : 'Reset to Defaults'}</span>
              </button>

              <button
                type="submit"
                disabled={saving || !isDirty}
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-zinc-950 font-semibold text-xs inline-flex items-center gap-1.5 transition-colors"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{saving ? 'Saving...' : 'Save Settings'}</span>
              </button>
            </div>
          </div>
        </form>
      )}
    </div>
  );
};
