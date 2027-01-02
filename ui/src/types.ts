export interface LibraryModel {
  id: string;
  name: string;
  path: string;
  full_path?: string;
  dir?: string;
  drive?: string;
  format?: string;
  quant?: string;
  family?: string;
  size_gb: number;
  active: boolean;
  jev?: boolean;
  draft_compatible?: boolean;
  draft_reason?: string;
}

export interface ConvertibleSource {
  name: string;
  path: string;
  dir: string;
  drive: string;
  kind: 'safetensors' | 'gguf';
  arch: string;
  shards: number;
  size_gb: number;
  has_vklm: boolean;
}

export interface DraftSidecar {
  id: string;
  name: string;
  path: string;
  dir: string;
  drive: string;
  kind: 'dflash' | 'dflash2' | 'solospec';
  family: string;
  size_gb: number;
  active: boolean;
  compatible?: boolean;
  compat_reason?: string;
}

export interface ScanRoot {
  path: string;
  free_gb?: number;
  custom: boolean;
}

export interface DriveInfo {
  root: string;
  label: string;
  kind: 'fixed' | 'removable' | 'network';
  total_gb: number;
  free_gb: number;
  suggested_dirs: string[];
}

export interface HardwareInfo {
  threads: number;
  ram_total_gb: number;
  ram_avail_gb: number;
  context: number;
  max_slots: number;
  jev: boolean;
}

export interface Capabilities {
  vision: boolean;
  asr: boolean;
  tts: boolean;
}

export interface AdapterItem {
  name: string;
  path: string;
  kind: 'peft' | 'safetensors' | 'gguf';
  size_mb: number;
}

export interface VectorItem {
  name: string;
  path: string;
  size_mb: number;
}

export interface EvalReportItem {
  name: string;
  path: string;
  model?: string;
  ppl?: number;
  ppl_tokens?: number;
  prefill_tok_per_s?: number;
  coding_passed?: number;
  coding_total?: number;
  json_passed?: number;
  json_total?: number;
  avg_think_tokens?: number;
  think_closed_pct?: number;
  refusal_count?: number;
  refusal_total?: number;
  refusal_rate_pct?: number;
  decode_tok_per_s?: number;
  elapsed_s?: number;
}

export interface EvalDelta {
  ppl?: number;
  coding_passed?: number;
  json_passed?: number;
  avg_think_tokens?: number;
  refusal_rate_pct?: number;
  decode_tok_per_s?: number;
}

export interface LoraAdapterInfo {
  path: string;
  scale: number;
  rank: number;
  modules: number;
}

export interface LibraryResponse {
  active_model: string;
  active_path: string;
  models_dir: string;
  default_dest_dir: string;
  dest_free_gb?: number;
  capabilities: Capabilities;
  hardware?: HardwareInfo;
  models: LibraryModel[];
  drafts?: DraftSidecar[];
  convertible?: ConvertibleSource[];
  adapters?: AdapterItem[];
  vectors?: VectorItem[];
  eval_reports?: EvalReportItem[];
  roots?: ScanRoot[];
}

export interface DrivesResponse {
  ok: boolean;
  drives: DriveInfo[];
  roots: ScanRoot[];
}

export interface SettingsAdvanced {
  temperature: number;
  top_p: number;
  top_k: number;
  presence_penalty: number;
  max_tokens: number;
  context: number;
  effort: string;
  thinking_budget: number;
  gpu_expert_cache: number;
  gpu_kv_max: number;
  threads: number;
}

export interface SpeculationInfo {
  active_mode: 'external_lm' | 'dflash' | 'solospec' | 'mtp' | 'copy' | 'none';
  active_path: string;
  active_name: string;
  supports_external_lm: boolean;
  supports_dflash: boolean;
  supports_solospec: boolean;
  mtp_active: boolean;
  mtp_enabled: boolean;
  copy_ahead: boolean;
  draft_tokens: number;
  dflash_block: number;
  draft_gpu_layers: number;
  target_family: string;
  target_size_gb: number;
}

export interface SettingsState {
  style: 'balanced' | 'coding' | 'creative';
  thinking: 'instant' | 'smart' | 'deep';
  length: 'short' | 'normal' | 'long' | 'max';
  pc_mode: 'max_speed' | 'multitask';
  draft_model: string;
  draft_active: boolean;
  lightning: boolean;
  solospec_on: boolean;
  solospec_available: boolean;
  solospec: string;
  solospec_detected: string;
  lora?: string;
  lora_adapters?: LoraAdapterInfo[];
  control_vector?: string;
  control_vector_scale?: number;
  control_vector_mode?: 'project' | 'add';
  control_vector_layers?: string;
  control_vector_active_layers?: number;
  speculation?: SpeculationInfo;
  system: string;
  ini_path: string;
  context: number;
  advanced: SettingsAdvanced;
}

export interface SessionSummary {
  id: string;
  title: string;
  model: string;
  tokens: number;
  updated: number;
}

export interface ToolCallItem {
  id: string;
  name: string;
  arguments: string;
}

export interface TurnTimings {
  prefill_s?: number;
  decode_s?: number;
  ttft_s?: number;
  total_s?: number;
  prefill_tok_per_s?: number;
  decode_tok_per_s?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  cached_tokens?: number;
  spec_drafted?: number;
  spec_accepted?: number;
  spec_rounds?: number;
  spec_kind?: number;
  terminal_reason?: string;
  output_outcome?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'tool';
  content: string;
  reasoning?: string;
  images?: string[];
  tool_calls?: ToolCallItem[];
  tool_call_id?: string;
  tool_name?: string;
  timings?: TurnTimings;
  finish_reason?: string;
  thinking_ms?: number;
  streaming?: boolean;
  error?: string;
}

export interface HfSearchResult {
  repo: string;
  downloads: number;
  likes: number;
  pipeline_tag: string;
  format_hint: string;
}

export interface HfVariant {
  name: string;
  label?: string;
  size_gb?: number;
  recommended?: boolean;
}

export interface ImportProgress {
  active: boolean;
  stage: string;
  file: string;
  pct: number;
  done_gb?: number;
  total_gb?: number;
  mbps?: number;
  eta_s?: number;
  detail: string;
  resultPath?: string;
  resultModel?: string;
  error?: string;
}

export interface ScanProgress {
  active: boolean;
  currentDir: string;
  detail: string;
  scannedDirs: number;
  elapsedMs: number;
  error?: string;
}

export interface JevChoice {
  label: string;
  probability: number;
}
