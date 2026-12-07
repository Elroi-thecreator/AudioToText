export type TranscriptionEngine =
  | 'gemini_sdk'
  | 'web_speech'
  | 'local_whisper'
  | 'mms_tamil'
  | 'browser_transformers';

export interface TranscriptSegment {
  id: number;
  start: number;
  end: number;
  text: string;
}

export interface TranscriptionResult {
  text: string;
  language: string;
  language_probability: number;
  duration: number;
  processing_time: number;
  model: string;
  task: string;
  segments: TranscriptSegment[];
}

export interface WhisperModelInfo {
  id: string;
  label: string;
  repo_id: string;
  tamil_quality: string;
  recommended: boolean;
  cached: boolean;
  loaded: boolean;
}

export interface GeminiModelInfo {
  id: string;
  label: string;
}

export interface MmsModelInfo {
  id: string;
  label: string;
  repo_id: string;
  cached: boolean;
  loaded: boolean;
}

export interface HealthResponse {
  status: string;
  mode: string;
  device: string;
  compute_type: string;
  cached_models: string[];
  loaded_models: string[];
  mms_tamil_cached?: boolean;
  mms_tamil_loaded?: boolean;
  nllb_1_3b_cached?: boolean;
  gemini_server_key?: boolean;
}

export interface JobStatusResponse {
  job_id: string;
  kind: 'transcribe' | 'download';
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  stage: string;
  message: string;
  progress: number;
  error: string | null;
  partial_result?: TranscriptionResult;
  result?: TranscriptionResult | { status: string; model: string; cached: boolean };
}
