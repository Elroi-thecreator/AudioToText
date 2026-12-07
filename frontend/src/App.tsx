import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Cloud,
  Copy,
  Cpu,
  Download,
  FileAudio,
  Globe,
  Loader2,
  Mic,
  Radio,
  ShieldCheck,
  Square,
  Trash2,
  Upload,
  WifiOff,
  Zap,
} from 'lucide-react';
import type {
  GeminiModelInfo,
  HealthResponse,
  JobStatusResponse,
  MmsModelInfo,
  TranscriptionEngine,
  TranscriptionResult,
  WhisperModelInfo,
} from './types';
import { BROWSER_MODELS, transcribeInBrowser } from './utils/browserWhisper';
import { buildSrt, buildVtt, downloadTextFile, formatTime } from './utils/export';

interface SpeechRecognitionInstance {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: {
      isFinal: boolean;
      [index: number]: { transcript: string };
    };
  };
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstance;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition || win.webkitSpeechRecognition || null;
}

export default function App() {
  const [engine, setEngine] = useState<TranscriptionEngine>('gemini_sdk');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [models, setModels] = useState<WhisperModelInfo[]>([]);
  const [mmsTamilInfo, setMmsTamilInfo] = useState<MmsModelInfo | null>(null);
  const [nllbInfo, setNllbInfo] = useState<MmsModelInfo | null>(null);
  const [geminiModels, setGeminiModels] = useState<GeminiModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('small');
  const [selectedBrowserModel, setSelectedBrowserModel] = useState<string>(BROWSER_MODELS[0].id);
  const [selectedGeminiModel, setSelectedGeminiModel] = useState<string>('gemini-3.8-flash');
  const [geminiApiKey, setGeminiApiKey] = useState<string>(
    () => localStorage.getItem('audiototext_gemini_key') || ''
  );

  const [language, setLanguage] = useState<string>('ta');
  const [task, setTask] = useState<'transcribe' | 'translate'>('transcribe');
  const [vadFilter, setVadFilter] = useState<boolean>(true);
  const [offlineOnly, setOfflineOnly] = useState<boolean>(false);

  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [recordingSeconds, setRecordingSeconds] = useState<number>(0);

  const [isLiveDictating, setIsLiveDictating] = useState<boolean>(false);
  const [interimText, setInterimText] = useState<string>('');

  const [isTranscribing, setIsTranscribing] = useState<boolean>(false);
  const [isDownloadingModel, setIsDownloadingModel] = useState<boolean>(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobMessage, setJobMessage] = useState<string>('');
  const [jobProgress, setJobProgress] = useState<number>(0);
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);

  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TranscriptionResult | null>(null);
  const [editedText, setEditedText] = useState<string>('');
  const [copied, setCopied] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const pollCancelRef = useRef<boolean>(false);
  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const [healthRes, modelsRes] = await Promise.all([
        fetch(`api/health?_=${Date.now()}`, { cache: 'no-store' }),
        fetch(`api/models?_=${Date.now()}`, { cache: 'no-store' }),
      ]);
      if (!healthRes.ok || !modelsRes.ok) {
        throw new Error('Local backend returned an error');
      }
      const healthData: HealthResponse = await healthRes.json();
      const modelsData: {
        models: WhisperModelInfo[];
        gemini_models?: GeminiModelInfo[];
        mms_tamil?: MmsModelInfo;
        nllb_1_3b?: MmsModelInfo;
      } = await modelsRes.json();
      setHealth(healthData);
      setModels(modelsData.models);
      if (modelsData.gemini_models) {
        setGeminiModels(modelsData.gemini_models);
      }
      if (modelsData.mms_tamil) {
        setMmsTamilInfo(modelsData.mms_tamil);
      }
      if (modelsData.nllb_1_3b) {
        setNllbInfo(modelsData.nllb_1_3b);
      }
      setBackendError(null);
    } catch {
      setHealth(null);
      setBackendError(
        'Backend server is not running on http://127.0.0.1:8010.'
      );
    }
  }, []);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    localStorage.setItem('audiototext_gemini_key', geminiApiKey);
  }, [geminiApiKey]);

  useEffect(() => {
    return () => {
      pollCancelRef.current = true;
      recognitionRef.current?.stop();
      if (audioUrl) {
        URL.revokeObjectURL(audioUrl);
      }
      if (timerRef.current) {
        window.clearInterval(timerRef.current);
      }
    };
  }, [audioUrl]);

  const setSelectedAudio = (file: File) => {
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
    }
    setAudioFile(file);
    setAudioUrl(URL.createObjectURL(file));
    setError(null);
  };

  const clearAudio = () => {
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
    }
    setAudioFile(null);
    setAudioUrl(null);
    setResult(null);
    setEditedText('');
    setInterimText('');
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleFileChange = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setSelectedAudio(files[0]);
  };

  const startRecording = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : 'audio/webm';
      const recorder = new MediaRecorder(stream, { mimeType });
      recordedChunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          recordedChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        const blob = new Blob(recordedChunksRef.current, { type: mimeType });
        const file = new File([blob], `tamil-recording-${Date.now()}.webm`, {
          type: mimeType,
        });
        setSelectedAudio(file);
      };

      recorder.start(250);
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
      setRecordingSeconds(0);
      timerRef.current = window.setInterval(() => {
        setRecordingSeconds((prev) => prev + 1);
      }, 1000);
    } catch {
      setError('Microphone access was denied or no microphone was found.');
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    setIsRecording(false);
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const startLiveDictation = () => {
    setError(null);
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setError(
        'Browser Web Speech API is not supported on this browser. Try Chrome/Safari or use Gemini SDK / Local Offline.'
      );
      return;
    }

    const recognition = new Ctor();
    recognition.lang = language === 'en' ? 'en-US' : 'ta-IN';
    recognition.continuous = true;
    recognition.interimResults = true;

    recognition.onresult = (event) => {
      let finalChunk = '';
      let interimChunk = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalChunk += transcript + ' ';
        } else {
          interimChunk += transcript;
        }
      }
      if (finalChunk) {
        setEditedText((prev) => (prev ? `${prev.trim()} ${finalChunk.trim()}` : finalChunk.trim()));
      }
      setInterimText(interimChunk);
    };

    recognition.onerror = (event) => {
      if (event.error !== 'no-speech' && event.error !== 'aborted') {
        setError(`Live dictation error: ${event.error}`);
      }
    };

    recognition.onend = () => {
      setIsLiveDictating(false);
      setInterimText('');
    };

    recognitionRef.current = recognition;
    recognition.start();
    setIsLiveDictating(true);
  };

  const stopLiveDictation = () => {
    recognitionRef.current?.stop();
    setIsLiveDictating(false);
    setInterimText('');
  };

  const pollJob = async (
    jobId: string,
    onUpdate?: (job: JobStatusResponse) => void
  ): Promise<JobStatusResponse> => {
    pollCancelRef.current = false;
    const startedAt = Date.now();
    setElapsedSeconds(0);

    while (!pollCancelRef.current) {
      setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000));
      const res = await fetch(`api/jobs/${jobId}?_=${Date.now()}`, {
        cache: 'no-store',
      });
      if (!res.ok) {
        throw new Error('Lost connection while checking job status.');
      }
      const job: JobStatusResponse = await res.json();
      setJobMessage(job.message);
      setJobProgress(job.progress);
      onUpdate?.(job);

      if (job.status === 'completed') {
        return job;
      }
      if (job.status === 'cancelled') {
        throw new Error('Transcription cancelled.');
      }
      if (job.status === 'failed') {
        throw new Error(job.error || job.message || 'Job failed');
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }

    throw new Error('Cancelled');
  };

  const handleDownloadModel = async (targetModel: string = selectedModel) => {
    setIsDownloadingModel(true);
    setJobMessage(`Starting download for '${targetModel}'...`);
    setJobProgress(5);
    setError(null);
    try {
      const formData = new FormData();
      formData.append('model', targetModel);
      const res = await fetch('api/models/download', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to start model download');
      }
      const { job_id } = (await res.json()) as { job_id: string };
      await pollJob(job_id);
      await refreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model download failed');
    } finally {
      setIsDownloadingModel(false);
    }
  };

  const handleTranscribe = async () => {
    if (!audioFile) {
      setError('Please record or upload a Tamil audio file first.');
      return;
    }

    setIsTranscribing(true);
    setError(null);

    if (engine === 'browser_transformers') {
      setJobMessage('Initializing in-browser AI model...');
      setJobProgress(5);
      try {
        const browserResult = await transcribeInBrowser(audioFile, {
          modelId: selectedBrowserModel,
          language,
          task,
          offlineOnly,
          onProgress: (pct, msg) => {
            setJobProgress(pct);
            setJobMessage(msg);
          },
        });
        setResult(browserResult);
        setEditedText(browserResult.text);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'In-browser transcription failed');
      } finally {
        setIsTranscribing(false);
      }
      return;
    }

    setJobMessage(
      engine === 'gemini_sdk'
        ? 'Uploading audio to Gemini SDK...'
        : 'Uploading audio to local server...'
    );
    setJobProgress(5);
    try {
      const formData = new FormData();
      formData.append('file', audioFile);
      formData.append(
        'engine',
        engine === 'gemini_sdk'
          ? 'gemini_sdk'
          : engine === 'mms_tamil'
            ? 'mms_tamil'
            : 'local_whisper'
      );
      formData.append('model', selectedModel);
      formData.append('gemini_model', selectedGeminiModel);
      formData.append('api_key', geminiApiKey.trim());
      formData.append('language', language);
      formData.append('task', task);
      formData.append('vad_filter', String(vadFilter));
      formData.append('offline_only', String(offlineOnly));

      const res = await fetch('api/transcribe', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to start transcription');
      }

      const { job_id } = (await res.json()) as { job_id: string };
      setActiveJobId(job_id);
      const finalJob = await pollJob(job_id, (job) => {
        if (job.partial_result) {
          setResult(job.partial_result);
          setEditedText(job.partial_result.text);
        }
      });

      const finalResult = finalJob.result as TranscriptionResult | undefined;
      if (finalResult) {
        setResult(finalResult);
        setEditedText(finalResult.text);
      }
      await refreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Transcription failed');
    } finally {
      setIsTranscribing(false);
      setActiveJobId(null);
    }
  };

  const handleCancelJob = async () => {
    if (!activeJobId) return;
    pollCancelRef.current = true;
    await fetch(`api/jobs/${activeJobId}/cancel`, { method: 'POST' }).catch(() => {});
    setIsTranscribing(false);
    setActiveJobId(null);
    setJobMessage('Cancelled.');
  };

  const handleCopy = async () => {
    if (!editedText) return;
    await navigator.clipboard.writeText(editedText);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const seekAudio = (seconds: number) => {
    if (!audioPlayerRef.current) return;
    audioPlayerRef.current.currentTime = seconds;
    audioPlayerRef.current.play().catch(() => {});
  };

  const activeModelInfo = models.find((m) => m.id === selectedModel);
  const busy = isTranscribing || isDownloadingModel;

  return (
    <div className="app-shell">
      <header className="header">
        <div className="title-group">
          <h1>தமிழ் குரல் எழுத்து · Tamil Audio to Text</h1>
          <p>
            Choose fast Gemini Cloud SDK, instant browser live dictation, or 100% offline local
            Whisper.
          </p>
        </div>

        <div
          className={`privacy-pill ${
            backendError && engine !== 'web_speech' && engine !== 'browser_transformers'
              ? 'offline-error'
              : ''
          }`}
        >
          {engine === 'local_whisper' || engine === 'mms_tamil' || engine === 'browser_transformers' ? (
            <ShieldCheck size={17} />
          ) : (
            <Zap size={17} />
          )}
          {engine === 'local_whisper' ? (
            <span>100% Local Offline (faster-whisper)</span>
          ) : engine === 'mms_tamil' ? (
            <span>100% Local Offline (Meta MMS Tamil)</span>
          ) : engine === 'browser_transformers' ? (
            <span>100% In-Browser Offline (Transformers.js)</span>
          ) : engine === 'gemini_sdk' ? (
            <span>Fast Cloud SDK (google-genai)</span>
          ) : (
            <span>Browser Live Speech (ta-IN)</span>
          )}
        </div>
      </header>

      {backendError && engine !== 'web_speech' && engine !== 'browser_transformers' && (
        <div className="error-banner" style={{ marginBottom: 18 }}>
          {backendError}
        </div>
      )}

      <div className="grid">
        <div className="stack">
          <section className="card stack">
            <h2>1. Transcription Engine</h2>

            <div className="engine-tabs">
              <button
                type="button"
                className={`engine-tab ${engine === 'gemini_sdk' ? 'active' : ''}`}
                onClick={() => setEngine('gemini_sdk')}
              >
                <strong>
                  <Cloud size={14} />
                  Gemini SDK
                </strong>
                <span>Fast & accurate</span>
              </button>

              <button
                type="button"
                className={`engine-tab ${engine === 'web_speech' ? 'active' : ''}`}
                onClick={() => setEngine('web_speech')}
              >
                <strong>
                  <Radio size={14} />
                  Live Mic
                </strong>
                <span>Instant speech</span>
              </button>

              <button
                type="button"
                className={`engine-tab ${engine === 'local_whisper' ? 'active' : ''}`}
                onClick={() => setEngine('local_whisper')}
              >
                <strong>
                  <WifiOff size={14} />
                  Whisper
                </strong>
                <span>100% local CPU</span>
              </button>

              <button
                type="button"
                className={`engine-tab ${engine === 'mms_tamil' ? 'active' : ''}`}
                onClick={() => setEngine('mms_tamil')}
              >
                <strong>
                  <Cpu size={14} />
                  MMS Tamil
                </strong>
                <span>Tamil specialist</span>
              </button>

              <button
                type="button"
                className={`engine-tab ${engine === 'browser_transformers' ? 'active' : ''}`}
                onClick={() => setEngine('browser_transformers')}
              >
                <strong>
                  <Globe size={14} />
                  Browser AI
                </strong>
                <span>Zero backend</span>
              </button>
            </div>

            {engine === 'gemini_sdk' && (
              <div className="info-banner">
                Uses the official <strong>google-genai</strong> SDK. Sends audio to Google Gemini
                API for fast, high-accuracy Tamil transcription in seconds.
              </div>
            )}

            {engine === 'web_speech' && (
              <div className="info-banner">
                Uses your browser&apos;s built-in <strong>Web Speech API (ta-IN)</strong> for
                instant live microphone dictation with zero server delay.
              </div>
            )}

            {engine === 'local_whisper' && (
              <div className="info-banner">
                Runs <strong>100% offline</strong> on this server&apos;s CPU via{' '}
                <code>faster-whisper</code>. Zero audio leaves your machine, but long files take
                longer on CPU.
              </div>
            )}

            {engine === 'mms_tamil' && (
              <div className="info-banner">
                Runs Meta&apos;s <strong>MMS 1B Tamil (tam)</strong> model <strong>100% offline</strong>{' '}
                on this server. Specialized for Tamil phonetics and regional speech without external APIs.
              </div>
            )}

            {engine === 'browser_transformers' && (
              <div className="info-banner">
                Runs Whisper <strong>100% inside your browser</strong> via{' '}
                <code>@huggingface/transformers</code> (WebGPU/WASM). Zero audio leaves your device
                and no backend server is needed once cached.
              </div>
            )}
          </section>

          {engine === 'web_speech' ? (
            <section className="card stack">
              <h2>
                <Mic size={18} />
                2. Instant Tamil Dictation
              </h2>

              <div className="field">
                <label htmlFor="live-lang">Dictation Language</label>
                <select
                  id="live-lang"
                  className="select"
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                >
                  <option value="ta">Tamil (தமிழ் - ta-IN)</option>
                  <option value="en">English (en-US)</option>
                </select>
              </div>

              <div className="button-row">
                {!isLiveDictating ? (
                  <button
                    className="button primary"
                    type="button"
                    onClick={startLiveDictation}
                    style={{ flex: 1 }}
                  >
                    <Mic size={16} />
                    Start Live Tamil Dictation
                  </button>
                ) : (
                  <button
                    className="button danger"
                    type="button"
                    onClick={stopLiveDictation}
                    style={{ flex: 1 }}
                  >
                    <Square size={16} />
                    Stop Dictation
                  </button>
                )}
              </div>

              {interimText && (
                <div className="progress-card">
                  <small style={{ color: 'var(--text-muted)' }}>Listening...</small>
                  <span>{interimText}</span>
                </div>
              )}
            </section>
          ) : (
            <>
              <section className="card stack">
                <h2>
                  <FileAudio size={18} />
                  2. Audio Input
                </h2>

                <div className="button-row">
                  {!isRecording ? (
                    <button className="button primary" onClick={startRecording} type="button">
                      <Mic size={16} />
                      Record Tamil Voice
                    </button>
                  ) : (
                    <button className="button danger" onClick={stopRecording} type="button">
                      <Square size={16} />
                      Stop Recording ({recordingSeconds}s)
                    </button>
                  )}
                  {audioFile && (
                    <button className="button" onClick={clearAudio} type="button" disabled={busy}>
                      <Trash2 size={15} />
                      Clear
                    </button>
                  )}
                </div>

                <div
                  className={`dropzone ${isDragging ? 'dragging' : ''}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                    handleFileChange(e.dataTransfer.files);
                  }}
                >
                  <Upload size={24} />
                  <p>{audioFile ? audioFile.name : 'Drop audio file here or click to browse'}</p>
                  <span>Supports WAV, MP3, M4A, OGG, WEBM, FLAC</span>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="audio/*,video/*"
                    hidden
                    onChange={(e) => handleFileChange(e.target.files)}
                  />
                </div>

                {audioUrl && (
                  <audio ref={audioPlayerRef} className="audio-preview" controls src={audioUrl} />
                )}
              </section>

              <section className="card stack">
                <h2>3. Engine Settings</h2>

                <div className="field">
                  <label htmlFor="language-select">Spoken Language</label>
                  <select
                    id="language-select"
                    className="select"
                    value={language}
                    onChange={(e) => setLanguage(e.target.value)}
                  >
                    <option value="ta">Tamil (தமிழ் - ta)</option>
                    <option value="auto">Auto-detect language</option>
                    <option value="en">English (en)</option>
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="task-select">Output Mode</label>
                  <select
                    id="task-select"
                    className="select"
                    value={task}
                    onChange={(e) => setTask(e.target.value as 'transcribe' | 'translate')}
                  >
                    <option value="transcribe">Transcribe in Tamil script (தமிழ்)</option>
                    <option value="translate">Translate Tamil speech to English</option>
                  </select>
                </div>

                {engine === 'gemini_sdk' ? (
                  <>
                    <div className="field">
                      <label htmlFor="gemini-model-select">Gemini Model</label>
                      <select
                        id="gemini-model-select"
                        className="select"
                        value={selectedGeminiModel}
                        onChange={(e) => setSelectedGeminiModel(e.target.value)}
                      >
                        {(geminiModels.length > 0
                          ? geminiModels
                          : [
                              {
                                id: 'gemini-3.8-flash',
                                label: 'Gemini 3.8 Flash (Fast & Accurate Tamil)',
                              },
                              {
                                id: 'gemini-3.5-transcribe',
                                label: 'Gemini 3.5 Transcribe (Dedicated STT)',
                              },
                            ]
                        ).map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    {!health?.gemini_server_key && (
                      <div className="field">
                        <label htmlFor="gemini-key-input">
                          Gemini API Key (stored only in your browser)
                        </label>
                        <input
                          id="gemini-key-input"
                          type="password"
                          className="input"
                          value={geminiApiKey}
                          onChange={(e) => setGeminiApiKey(e.target.value)}
                          placeholder="AIza..."
                        />
                      </div>
                    )}
                  </>
                ) : engine === 'mms_tamil' ? (
                  <>
                    <div className="model-meta">
                      <span>Meta MMS 1B · Tamil (tam adapter)</span>
                      {mmsTamilInfo?.cached ? (
                        <span className="badge-cached">Cached Offline</span>
                      ) : (
                        <span className="badge-download">1-time download</span>
                      )}
                    </div>

                    {mmsTamilInfo && !mmsTamilInfo.cached && (
                      <button
                        className="button"
                        type="button"
                        onClick={() => handleDownloadModel('mms_tamil')}
                        disabled={busy || !health}
                      >
                        {isDownloadingModel ? (
                          <>
                            <Loader2 size={16} className="spin" />
                            Downloading... ({elapsedSeconds}s)
                          </>
                        ) : (
                          <>
                            <Download size={16} />
                            Pre-download MMS Tamil for Offline Use
                          </>
                        )}
                      </button>
                    )}

                    {task === 'translate' && (
                      <>
                        <div className="model-meta">
                          <span>NLLB-200 1.3B · Tamil→English (freed from RAM after run)</span>
                          {nllbInfo?.cached ? (
                            <span className="badge-cached">Cached Offline</span>
                          ) : (
                            <span className="badge-download">5.13 GB · 1-time download</span>
                          )}
                        </div>

                        {nllbInfo && !nllbInfo.cached && (
                          <button
                            className="button"
                            type="button"
                            onClick={() => handleDownloadModel('nllb_1_3b')}
                            disabled={busy || !health}
                          >
                            {isDownloadingModel ? (
                              <>
                                <Loader2 size={16} className="spin" />
                                Downloading... ({elapsedSeconds}s)
                              </>
                            ) : (
                              <>
                                <Download size={16} />
                                Pre-download NLLB-200 1.3B (5.13 GB)
                              </>
                            )}
                          </button>
                        )}
                      </>
                    )}

                    <label className="toggle-row">
                      <div>
                        <strong>Strict Offline Mode</strong>
                        <small>Fail if model is not cached locally</small>
                      </div>
                      <input
                        type="checkbox"
                        checked={offlineOnly}
                        onChange={(e) => setOfflineOnly(e.target.checked)}
                      />
                    </label>
                  </>
                ) : engine === 'browser_transformers' ? (
                  <>
                    <div className="field">
                      <label htmlFor="browser-model-select">In-Browser ONNX Model</label>
                      <select
                        id="browser-model-select"
                        className="select"
                        value={selectedBrowserModel}
                        onChange={(e) => setSelectedBrowserModel(e.target.value)}
                      >
                        {BROWSER_MODELS.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                      <div className="model-meta">
                        <span>
                          {BROWSER_MODELS.find((m) => m.id === selectedBrowserModel)?.note}
                        </span>
                        <span className="badge-cached">Browser Cache</span>
                      </div>
                    </div>

                    <label className="toggle-row">
                      <div>
                        <strong>Strict Offline Mode</strong>
                        <small>Only use models already cached in browser storage</small>
                      </div>
                      <input
                        type="checkbox"
                        checked={offlineOnly}
                        onChange={(e) => setOfflineOnly(e.target.checked)}
                      />
                    </label>
                  </>
                ) : (
                  <>
                    <div className="field">
                      <label htmlFor="model-select">Local Whisper Model</label>
                      <select
                        id="model-select"
                        className="select"
                        value={selectedModel}
                        onChange={(e) => setSelectedModel(e.target.value)}
                      >
                        {models.length > 0 ? (
                          models.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.label} {m.cached ? '✓ Cached' : ''}
                            </option>
                          ))
                        ) : (
                          <option value="small">Small (~465 MB)</option>
                        )}
                      </select>

                      {activeModelInfo && (
                        <div className="model-meta">
                          <span>{activeModelInfo.tamil_quality}</span>
                          {activeModelInfo.cached ? (
                            <span className="badge-cached">Cached Offline</span>
                          ) : (
                            <span className="badge-download">1-time download</span>
                          )}
                        </div>
                      )}
                    </div>

                    {activeModelInfo && !activeModelInfo.cached && (
                      <button
                        className="button"
                        type="button"
                        onClick={() => handleDownloadModel(selectedModel)}
                        disabled={busy || !health}
                      >
                        {isDownloadingModel ? (
                          <>
                            <Loader2 size={16} className="spin" />
                            Downloading... ({elapsedSeconds}s)
                          </>
                        ) : (
                          <>
                            <Download size={16} />
                            Pre-download Model for Offline Use
                          </>
                        )}
                      </button>
                    )}

                    <label className="toggle-row">
                      <div>
                        <strong>Strict Offline Mode</strong>
                        <small>Fail if model is not cached locally</small>
                      </div>
                      <input
                        type="checkbox"
                        checked={offlineOnly}
                        onChange={(e) => setOfflineOnly(e.target.checked)}
                      />
                    </label>

                    <label className="toggle-row">
                      <div>
                        <strong>Silence Filter (VAD)</strong>
                        <small>Skip non-speech silence for faster output</small>
                      </div>
                      <input
                        type="checkbox"
                        checked={vadFilter}
                        onChange={(e) => setVadFilter(e.target.checked)}
                      />
                    </label>
                  </>
                )}

                <div className="button-row">
                  <button
                    className="button primary"
                    type="button"
                    onClick={handleTranscribe}
                    disabled={busy || !audioFile || (!health && engine !== 'browser_transformers')}
                    style={{ flex: 1 }}
                  >
                    {isTranscribing ? (
                      <>
                        <Loader2 size={16} className="spin" />
                        Transcribing ({jobProgress}%)
                      </>
                    ) : (
                      <>
                        {engine === 'gemini_sdk' ? (
                          <Zap size={16} />
                        ) : engine === 'browser_transformers' ? (
                          <Globe size={16} />
                        ) : (
                          <WifiOff size={16} />
                        )}
                        {engine === 'gemini_sdk'
                          ? 'Transcribe with Gemini SDK'
                          : engine === 'browser_transformers'
                            ? 'Transcribe in Browser (Offline)'
                            : engine === 'mms_tamil'
                              ? 'Transcribe with MMS Tamil'
                              : 'Transcribe Offline'}
                      </>
                    )}
                  </button>
                  {isTranscribing && activeJobId && (
                    <button className="button danger" type="button" onClick={handleCancelJob}>
                      <Square size={15} />
                      Cancel
                    </button>
                  )}
                </div>

                {busy && (
                  <div className="progress-card">
                    <div className="progress-header">
                      <span>{jobMessage || 'Working...'}</span>
                      <span>
                        {jobProgress}% · {elapsedSeconds}s
                      </span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${jobProgress}%` }} />
                    </div>
                  </div>
                )}
              </section>
            </>
          )}
        </div>

        <section className="card stack">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 10,
            }}
          >
            <h2 style={{ margin: 0 }}>தமிழ் உரை (Tamil Transcript)</h2>
            <div className="button-row">
              <button
                className="button"
                type="button"
                onClick={handleCopy}
                disabled={!editedText}
              >
                {copied ? <Check size={15} /> : <Copy size={15} />}
                {copied ? 'Copied' : 'Copy'}
              </button>
              <button
                className="button"
                type="button"
                onClick={() => downloadTextFile('tamil-transcript.txt', editedText)}
                disabled={!editedText}
              >
                <Download size={15} />
                .TXT
              </button>
              <button
                className="button"
                type="button"
                onClick={() =>
                  result && downloadTextFile('tamil-transcript.srt', buildSrt(result.segments))
                }
                disabled={!result?.segments.length}
              >
                .SRT
              </button>
              <button
                className="button"
                type="button"
                onClick={() =>
                  result && downloadTextFile('tamil-transcript.vtt', buildVtt(result.segments))
                }
                disabled={!result?.segments.length}
              >
                .VTT
              </button>
            </div>
          </div>

          {error && <div className="error-banner">{error}</div>}

          {result && (
            <div className="stats-bar">
              <span className="stat-chip">
                Language: {result.language} ({Math.round(result.language_probability * 100)}%)
              </span>
              {result.duration > 0 && <span className="stat-chip">Audio: {result.duration}s</span>}
              <span className="stat-chip">Processed in: {result.processing_time}s</span>
              <span className="stat-chip">Model: {result.model}</span>
            </div>
          )}

          <textarea
            className="transcript-box"
            value={editedText}
            onChange={(e) => setEditedText(e.target.value)}
            placeholder="உங்கள் தமிழ் உரை இங்கே தோன்றும்... (Your Tamil transcript will appear here)"
          />

          {result && result.segments.length > 0 && (
            <div className="stack" style={{ gap: 10 }}>
              <h2 style={{ margin: 0, fontSize: '0.95rem' }}>
                Timestamped Segments (click to jump audio)
              </h2>
              <div className="segments-list">
                {result.segments.map((seg) => (
                  <button
                    key={seg.id}
                    type="button"
                    className="segment-item"
                    onClick={() => seekAudio(seg.start)}
                  >
                    <span className="segment-time">
                      {formatTime(seg.start)} → {formatTime(seg.end)}
                    </span>
                    <span>{seg.text}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
