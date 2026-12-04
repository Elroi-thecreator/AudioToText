import { env, pipeline, type AutomaticSpeechRecognitionPipeline } from '@huggingface/transformers';
import type { TranscriptSegment, TranscriptionResult } from '../types';

export interface BrowserModelOption {
  id: string;
  label: string;
  note: string;
}

export const BROWSER_MODELS: BrowserModelOption[] = [
  {
    id: 'onnx-community/whisper-tiny',
    label: 'Browser Whisper Tiny (~40 MB)',
    note: 'Fastest in-browser WASM/WebGPU · low RAM',
  },
  {
    id: 'onnx-community/whisper-base',
    label: 'Browser Whisper Base (~75 MB)',
    note: 'Balanced speed & Tamil accuracy in browser',
  },
  {
    id: 'onnx-community/whisper-small',
    label: 'Browser Whisper Small (~250 MB)',
    note: 'Best in-browser Tamil accuracy · slower initial load',
  },
];

let cachedModelId: string | null = null;
let cachedPipeline: AutomaticSpeechRecognitionPipeline | null = null;

/** Decode any browser-playable audio File/Blob to 16 kHz mono Float32Array PCM. */
export async function decodeAudioBlobTo16kMono(file: Blob): Promise<{
  pcm: Float32Array;
  duration: number;
}> {
  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const targetRate = 16000;
    const targetLength = Math.max(1, Math.ceil(decoded.duration * targetRate));
    const offlineCtx = new OfflineAudioContext(1, targetLength, targetRate);
    const source = offlineCtx.createBufferSource();
    source.buffer = decoded;
    source.connect(offlineCtx.destination);
    source.start(0);
    const rendered = await offlineCtx.startRendering();
    return {
      pcm: rendered.getChannelData(0),
      duration: Math.round(decoded.duration * 100) / 100,
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}

export interface BrowserTranscribeOptions {
  modelId: string;
  language: string;
  task: 'transcribe' | 'translate';
  offlineOnly: boolean;
  onProgress?: (pct: number, message: string) => void;
}

/** Transcribe audio 100% inside the browser using @huggingface/transformers (WebGPU/WASM). */
export async function transcribeInBrowser(
  file: Blob,
  opts: BrowserTranscribeOptions
): Promise<TranscriptionResult> {
  const t0 = performance.now();
  opts.onProgress?.(5, 'Decoding audio in browser (16 kHz mono)...');
  const { pcm, duration } = await decodeAudioBlobTo16kMono(file);

  env.allowLocalModels = false;
  env.allowRemoteModels = !opts.offlineOnly;

  if (!cachedPipeline || cachedModelId !== opts.modelId) {
    cachedPipeline = null;
    cachedModelId = null;

    const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
    const device = hasWebGpu ? 'webgpu' : 'wasm';
    opts.onProgress?.(15, `Loading ${opts.modelId} (${device.toUpperCase()})...`);

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const pipe = await (pipeline as any)('automatic-speech-recognition', opts.modelId, {
      device,
      dtype: device === 'webgpu' ? 'fp32' : 'q8',
      progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
        if (info.status === 'progress' && typeof info.progress === 'number') {
          const pct = Math.min(75, Math.max(15, Math.round(15 + (info.progress / 100) * 60)));
          opts.onProgress?.(pct, `Downloading ${info.file || 'model'} (${Math.round(info.progress)}%)...`);
        }
      },
    });
    cachedPipeline = pipe as AutomaticSpeechRecognitionPipeline;
    cachedModelId = opts.modelId;
  }

  opts.onProgress?.(80, 'Running in-browser speech recognition...');
  const langParam = !opts.language || opts.language === 'auto' ? undefined : opts.language;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const output: any = await (cachedPipeline as any)(pcm, {
    language: langParam,
    task: opts.task,
    return_timestamps: true,
    chunk_length_s: 30,
    stride_length_s: 5,
  });

  const chunks: Array<{ timestamp?: [number | null, number | null]; text?: string }> =
    Array.isArray(output?.chunks) ? output.chunks : [];

  const segments: TranscriptSegment[] = chunks
    .map((chunk, idx) => {
      const start = typeof chunk.timestamp?.[0] === 'number' ? chunk.timestamp[0] : 0;
      const end =
        typeof chunk.timestamp?.[1] === 'number' ? chunk.timestamp[1] : duration;
      return {
        id: idx,
        start: Math.round(start * 100) / 100,
        end: Math.round(end * 100) / 100,
        text: (chunk.text || '').trim(),
      };
    })
    .filter((s) => s.text.length > 0);

  const fullText = (output?.text || segments.map((s) => s.text).join(' ')).trim();
  if (segments.length === 0 && fullText) {
    segments.push({ id: 0, start: 0, end: duration, text: fullText });
  }

  const elapsed = Math.round(((performance.now() - t0) / 1000) * 100) / 100;
  opts.onProgress?.(100, `Completed in browser in ${elapsed}s`);

  return {
    text: fullText,
    language: langParam || 'ta',
    language_probability: 1.0,
    duration,
    processing_time: elapsed,
    model: opts.modelId,
    task: opts.task,
    segments,
  };
}
