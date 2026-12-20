export interface AgentRun {
  task_name: string;
  running_count: number;
  total_runs: number;
  failed_runs: number;
  last_status: string | null;
  last_result_summary: string | null;
}

export interface RecentAgentRun {
  task_name: string;
  status: string;
  duration_seconds: number;
  completed_at: number;
  result_summary: string | null;
  error_text: string | null;
  result_metadata?: {
    strategy_used?: string | null;
    requested_strategy?: string | null;
    candidate_count?: number | null;
    grouping_strategy_used?: string | null;
    requested_grouping_strategy?: string | null;
    group_count?: number | null;
  };
}

export interface ProviderUsage {
  task_name: string | null;
  provider_key: string;
  provider_name: string;
  model_name: string;
  calls_last_hour: number;
  calls_last_day: number;
  failures_last_hour: number;
  failures_last_day: number;
  skips_last_hour: number;
  skips_last_day: number;
  avg_duration_last_hour: number;
  avg_duration_last_day: number;
  top_failure_reason_last_day: string | null;
  top_skip_reason_last_day: string | null;
  active_admission_reason: string | null;
  active_admission_category: string | null;
  active_retry_delay_seconds: number | null;
  input_tokens_last_hour: number;
  input_tokens_last_day: number;
  output_tokens_last_hour: number;
  output_tokens_last_day: number;
  cached_input_tokens_last_hour: number;
  cached_input_tokens_last_day: number;
  cache_write_tokens_last_hour: number;
  cache_write_tokens_last_day: number;
  reasoning_tokens_last_hour: number;
  reasoning_tokens_last_day: number;
  total_tokens_last_hour: number;
  total_tokens_last_day: number;
  token_usage_source: string | null;
  cost_last_hour: number | null;
  cost_last_day: number | null;
}

export interface RecentMemory {
  id: string;
  title: string;
  summary: string | null;
  type: string;
  status: string;
  updated_at: string;
  tags: string[];
}

export interface FailedTask {
  id: string;
  task_name: string;
  status: string;
  retries_count: number;
  max_retries: number;
  last_error: string | null;
}

export interface RecentLog {
  id: number;
  created_at: number;
  level: string;
  logger_name: string;
  source: string;
  message: string;
}

export interface QueueDiagnostic {
  task_name: string;
  pending_state: string;
  priority: number;
  age_seconds: number;
  trigger: string | null;
  workspace_id: string | null;
  ready_in_seconds: number;
  overdue_seconds: number;
}

export interface TopReadMemory {
  id: string;
  title: string;
  type: string;
  status: string;
  read_count: number;
}

export interface OverviewResponse {
  memories: { total: number };
  memory_metrics: {
    total_memory_lines: number;
    total_lines_compressed: number;
    thought_buffer_entries: number;
  };
  token_usage: {
    provider_calls_last_hour: number;
    provider_calls_last_day: number;
    input_tokens_last_hour: number;
    input_tokens_last_day: number;
    output_tokens_last_hour: number;
    output_tokens_last_day: number;
    cached_input_tokens_last_hour: number;
    cached_input_tokens_last_day: number;
    cache_write_tokens_last_hour: number;
    cache_write_tokens_last_day: number;
    reasoning_tokens_last_hour: number;
    reasoning_tokens_last_day: number;
    total_tokens_last_hour: number;
    total_tokens_last_day: number;
    token_usage_source: string | null;
    cost_last_hour: number;
    cost_last_day: number;
    unpriced_calls_last_day: number;
  };
  tasks: { failed_count: number };
  embeddings: { backend: string | null; model_name: string | null; model_cached: boolean };
  storage: { sqlite_bytes: number };
  agent_runs: AgentRun[];
  recent_agent_runs: RecentAgentRun[];
  provider_usage: ProviderUsage[];
  journal: { pending_count: number };
  recent_memories: RecentMemory[];
  failed_tasks: FailedTask[];
  recent_logs: RecentLog[];
  queue_diagnostics: QueueDiagnostic[];
  top_read_memories: TopReadMemory[];
  top_read_memories_active: TopReadMemory[];
}

export interface HealthResponse {
  status: string;
  storage_backend: string | null;
  workspace_id: string | null;
  workspace_root: string | null;
  memory_path: string | null;
  db_path: string | null;
  runtime_active: boolean;
  client_count: number;
  task_queue_enabled: boolean;
}

export interface MemorySearchResult {
  memory_id: string;
  title: string;
  summary: string | null;
  memory_type: string;
  status: string;
  tags: string[];
  workspace_ids: string[];
  score: number;
}

export interface MemorySearchResponse {
  results: MemorySearchResult[];
}

export interface MemoryDetailResponse {
  record: {
    id: string;
    title: string;
    content: string;
    summary: string | null;
    type: string;
    status: string;
    created_at: string;
    updated_at: string;
    workspace_ids: string[];
    tags: string[];
    metadata: Record<string, unknown>;
  };
  relationships: {
    incoming: Array<{ source_id: string; target_id: string; link_type: string; context: string }>;
    outgoing: Array<{ source_id: string; target_id: string; link_type: string; context: string }>;
  };
  superseded: Array<{
    id: string;
    title: string;
    summary: string | null;
    type: string;
    status: string;
  }>;
}

export interface AIConversation {
  id: number;
  request_id: string;
  workspace_id: string | null;
  task_name: string | null;
  task_id: string | null;
  provider_name: string;
  model_name: string;
  status: string;
  error_text: string | null;
  reason_category?: string | null;
  reason_code?: string | null;
  retry_delay_seconds?: number | null;
  started_at: number;
  completed_at: number;
  duration_seconds: number;
  prompt_text: string;
  response_text: string;
}

export interface AIConversationListResponse {
  conversations: AIConversation[];
}

export interface RuntimeLogSummaryResponse {
  total: number;
  by_level: Record<string, number>;
  by_source: Record<string, number>;
}

export interface NerdStat {
  key: string;
  label: string;
  value: number;
  unit: string | null;
}

export interface AgentThroughputBucket {
  bucket_start: number;
  total_runs: number;
  completed_runs: number;
  failed_runs: number;
  retry_runs: number;
  avg_duration_seconds: number;
}

export interface ProviderLatencyBucket {
  bucket_start: number;
  provider_key: string;
  provider_name: string;
  model_name: string;
  call_count: number;
  failure_count: number;
  avg_duration_seconds: number;
  p95_duration_seconds: number;
}

export interface GraphTopology {
  total_memories: number;
  total_links: number;
  average_degree: number;
  orphan_count: number;
  orphan_rate: number;
  graph_supported_count: number;
  graph_supported_rate: number;
  link_type_counts: Record<string, number>;
}

export interface MemoryLifecycle {
  by_status: Record<string, number>;
  by_type: Record<string, number>;
  total_content_bytes: number;
  median_content_bytes: number;
  cold_memory_count: number;
  cold_memory_rate: number;
  never_surfaced_count: number;
  stale_count: number;
  degraded_count: number;
}

export interface SearchQuality {
  semantic_enabled: boolean;
  degraded: boolean;
  fallback_count: number;
  rebuild_count: number;
  graph_supported_count: number;
  graph_supported_rate: number;
  never_surfaced_count: number;
  last_error: string | null;
}

export interface CountBucket {
  key: string;
  label: string;
  count: number;
}

export interface Composition {
  by_workspace: CountBucket[];
  by_tag: CountBucket[];
  by_content_tag: CountBucket[];
  by_provenance_tag: CountBucket[];
  by_type: CountBucket[];
  by_status: CountBucket[];
}

export interface Distributions {
  created_age_buckets: CountBucket[];
  updated_age_buckets: CountBucket[];
  content_size_buckets: CountBucket[];
}

export interface MemoryTimelineBucket {
  bucket_start: number;
  created_count: number;
  updated_count: number;
  total_content_bytes: number;
}

export interface MaintenanceEvent {
  task_id: string;
  task_name: string;
  status: string;
  completed_at: number;
  bucket_start: number;
  duration_seconds: number;
  result_summary: string | null;
  strategy_used: string | null;
  impact_summary: string | null;
  candidate_count: number | null;
  group_count: number | null;
  created_count: number | null;
  merged_count: number | null;
  updated_count: number | null;
  archived_count: number | null;
  lines_compressed: number | null;
  meaningful_actions: number | null;
}

export interface TimeCountBucket {
  bucket_start: number;
  count: number;
}

export interface TimeShareBucket {
  bucket_start: number;
  count: number;
  share: number;
}

export interface CountSeries {
  key: string;
  label: string;
  buckets: TimeCountBucket[];
}

export interface ShareSeries {
  key: string;
  label: string;
  buckets: TimeShareBucket[];
}

export interface LifecycleTrends {
  status_events: CountSeries[];
  never_surfaced_backlog: TimeCountBucket[];
  cold_tail: TimeCountBucket[];
  quality_signals: CountSeries[];
}

export interface GrowthDynamics {
  top_tag_trends: CountSeries[];
  workspace_contribution_share: ShareSeries[];
}

export interface QualityMemoryRow {
  memory_id: string;
  title: string;
  summary: string | null;
  memory_type: string;
  status: string;
  updated_at: string;
  tags: string[];
  producer: QualityProducer;
}

export interface QualityProducer {
  task_id: string;
  task_name: string;
  tool_name: string;
  provider_key: string;
  provider_name: string;
  model_name: string;
}

export interface QualityProducerAttribution {
  signal_key: string;
  signal_label: string;
  count: number;
  repeated: boolean;
  producer: QualityProducer;
}

export interface QualityRemediationSignal {
  idempotency_key: string;
  defect_family: string;
  defect_label: string;
  count: number;
  threshold: number;
  policy_version: string;
  window_start: number;
  window_end: number;
  memory_ids: string[];
  producer: QualityProducer;
  work_item_id: string | null;
  work_item_status: string | null;
}

export interface QualitySignalDrilldown {
  key: string;
  label: string;
  count: number;
  records: QualityMemoryRow[];
}

export interface QualityDrilldown {
  signals: QualitySignalDrilldown[];
  producer_attributions: QualityProducerAttribution[];
}

export interface QualityRemediation {
  stats: NerdStat[];
  activity: CountSeries[];
  signals: QualityRemediationSignal[];
}

export interface RetrievalSummary {
  search_invocations: number;
  search_hits: number;
  zero_result_searches: number;
  read_events: number;
  unique_search_memories: number;
  unique_read_memories: number;
}

export interface RetrievalCallerKindRow {
  key: string;
  label: string;
  search_invocations: number;
  search_hits: number;
  zero_result_searches: number;
  read_events: number;
  total_events: number;
}

export interface RetrievalQueryFamilyRow {
  key: string;
  label: string;
  search_invocations: number;
  search_hits: number;
  zero_result_searches: number;
  unique_search_memories: number;
  converted_search_hits: number;
  conversion_rate: number;
}

export interface RetrievalFunnel {
  search_hits: number;
  converted_search_hits: number;
  conversion_rate: number;
}

export interface RetrievalConversionMemoryRow {
  memory_id: string;
  title: string;
  memory_type: string;
  status: string;
  tags: string[];
  read_count: number;
  search_count: number;
  converted_search_count: number;
  conversion_rate: number;
  last_read_at: number | null;
  last_search_at: number | null;
}

export interface RetrievalEngagementEvidence {
  memory_id: string;
  query_family_key: string;
  evidence_kind: string;
  strength: string;
  exposure_count: number;
  co_result_read: boolean;
  graph_provenance: Record<string, unknown>;
}

export interface RetrievalMemoryRow {
  memory_id: string;
  title: string;
  memory_type: string;
  status: string;
  tags: string[];
  read_count: number;
  search_count: number;
  total_count: number;
  last_read_at: number | null;
  last_search_at: number | null;
}

export interface RetrievalTagRow {
  key: string;
  label: string;
  read_count: number;
  search_count: number;
  total_count: number;
}

export interface RetrievalTagTimeline {
  key: string;
  label: string;
  read_buckets: TimeCountBucket[];
  search_buckets: TimeCountBucket[];
}

export interface RetrievalMetrics {
  summary: RetrievalSummary;
  funnel: RetrievalFunnel;
  by_caller_kind: RetrievalCallerKindRow[];
  top_query_families: RetrievalQueryFamilyRow[];
  top_zero_result_query_families: RetrievalQueryFamilyRow[];
  top_read_memories: RetrievalMemoryRow[];
  top_search_memories: RetrievalMemoryRow[];
  low_conversion_memories: RetrievalConversionMemoryRow[];
  engagement_evidence: RetrievalEngagementEvidence[];
  top_tags: RetrievalTagRow[];
  tag_timelines: RetrievalTagTimeline[];
}

export interface MaintenanceSummaryRow {
  key: string;
  label: string;
  task_names: string[];
  total_runs: number;
  completed_runs: number;
  failed_runs: number;
  retry_runs: number;
  created_count: number;
  merged_count: number;
  updated_count: number;
  archived_count: number;
  degraded_count: number;
  restored_count: number;
  meaningful_actions: number;
  lines_compressed: number;
  delta_total: number;
}

export interface MaintenanceAgentYieldRow extends MaintenanceSummaryRow {
  family_key: string;
  family_label: string;
  actions_per_completed_run: number;
  lines_per_completed_run: number;
  delta_per_completed_run: number;
}

export interface MaintenanceDeltaBucket {
  bucket_start: number;
  created_count: number;
  merged_count: number;
  updated_count: number;
  archived_count: number;
  degraded_count: number;
  restored_count: number;
  meaningful_actions: number;
  lines_compressed: number;
}

export interface MaintenanceDeltaSeries {
  key: string;
  label: string;
  task_names: string[];
  buckets: MaintenanceDeltaBucket[];
}

export interface MaintenanceSummary {
  by_family: MaintenanceSummaryRow[];
  by_agent: MaintenanceAgentYieldRow[];
  family_delta_series: MaintenanceDeltaSeries[];
}

export interface Timelines {
  memory_activity: MemoryTimelineBucket[];
}

export interface MaintenanceMetrics {
  events: MaintenanceEvent[];
}

export interface NerdAlert {
  key: string;
  severity: 'info' | 'warning' | 'error';
  label: string;
  message: string;
  value: number;
  threshold: number | null;
  unit: string | null;
}

export interface TaskRouteAudit {
  task_name: string;
  task_class: string;
  execution_kind: string;
  low_priority: boolean;
  configured_primary_route: string | null;
  configured_fallback_routes: string[];
  resolved_provider_key: string | null;
  resolved_model_name: string | null;
  resolved_provider_type: string | null;
  resolved_supports_agentic: boolean | null;
  recent_provider_key: string | null;
  recent_model_name: string | null;
  recent_status: string | null;
  recent_success_count: number;
  recent_failure_count: number;
  on_primary_route: boolean | null;
}

export interface ProviderPolicyTaskRollup {
  task_name: string;
  route_exhaustion_count: number;
  legacy_fallback_denied_count: number;
  admission_skip_count: number;
  top_skip_provider_key: string | null;
  top_skip_model_name: string | null;
  top_skip_reason_code: string | null;
  active_admission_provider_count: number;
}

export interface ProviderPolicyProviderRollup {
  provider_key: string;
  provider_name: string;
  model_name: string;
  admission_skip_count: number;
  distinct_task_count: number;
  top_task_name: string | null;
  top_reason_code: string | null;
  active_admission_reason: string | null;
  active_admission_category: string | null;
  active_retry_delay_seconds: number | null;
}

export interface ProviderPolicyMetrics {
  stats: NerdStat[];
  by_task: ProviderPolicyTaskRollup[];
  by_provider: ProviderPolicyProviderRollup[];
}

export interface CurationMetricsPayload {
  window_hours: number;
  run_states: Record<string, number>;
  run_outcomes: Record<string, number>;
  operation_counts: Record<string, number>;
  receipt_statuses: Record<string, number>;
  rejection_reasons: Record<string, number>;
  no_op_runs: number;
  candidate: {
    total: number;
    dispositions: Record<string, number>;
    no_op_candidates: number;
    cooldown_candidates: number;
  };
  specialist_routes: {
    total: number;
    by_family: Record<string, number>;
    by_reason: Record<string, number>;
    by_status: Record<string, number>;
  };
  provider_disclosure: {
    mutation_events_with_provider: number;
    mutation_events_without_provider: number;
    by_provider: Record<string, number>;
  };
  history: {
    event_count: number;
    applied_event_count: number;
    restorable_event_count: number;
    restore_request_count: number;
    restore_requests_by_status: Record<string, number>;
    restore_available: boolean;
  };
  retrieval_quality: {
    sampled_action_count: number;
    verified_receipt_count: number;
    productive_quality_count: number;
    outcome_counts: Record<string, number>;
    unobserved_reason_counts: Record<string, number>;
    evaluated_action_count: number;
    quality_observed_action_count: number;
    no_query_action_count: number;
    structural_only_action_count: number;
    retrieval_regression_count: number;
    useful_work_count: number;
    useful_work_observed_action_count: number;
    useful_work_rate: number;
    content_evaluated_action_count: number;
    content_quality_improved_count: number;
    content_quality_neutral_count: number;
    content_quality_regression_count: number;
    content_quality_delta: number;
  };
  verified_yield: number;
  verified_receipt_count: number;
  terminal_receipt_count: number;
}

export interface NerdMetricsResponse {
  generated_at: number;
  window_hours: number;
  bucket_minutes: number;
  stats: NerdStat[];
  queue_snapshot: {
    runnable_count: number;
    scheduled_count: number;
    oldest_age_seconds: number;
  };
  graph_topology: GraphTopology;
  memory_lifecycle: MemoryLifecycle;
  composition: Composition;
  distributions: Distributions;
  timelines: Timelines;
  maintenance: MaintenanceMetrics;
  lifecycle_trends: LifecycleTrends;
  growth_dynamics: GrowthDynamics;
  quality_drilldown: QualityDrilldown;
  quality_remediation: QualityRemediation;
  retrieval: RetrievalMetrics;
  maintenance_summary: MaintenanceSummary;
  search_quality: SearchQuality;
  route_audit: TaskRouteAudit[];
  provider_policy: ProviderPolicyMetrics;
  curation: CurationMetricsPayload;
  alerts: NerdAlert[];
  agent_throughput: AgentThroughputBucket[];
  provider_latency: ProviderLatencyBucket[];
}

export interface SelectorStatsSummary {
  total_runs: number;
  selector_signal_runs: number;
  fresh_selector_runs: number;
  seeded_claimed_runs: number;
  unknown_runs: number;
  fallback_runs: number;
  mutation_runs: number;
  no_op_runs: number;
  total_mutations: number;
  total_tool_calls: number;
  average_candidate_count: number | null;
}

export interface SelectorClassificationBreakdown {
  key: string;
  label: string;
  runs: number;
}

export interface SelectorOutcomeRow {
  task_name: string;
  strategy_used: string;
  strategy_selection_mode: string;
  reason_family: string;
  run_classification: string;
  runs: number;
  fallback_count: number;
  mutation_runs: number;
  total_mutations: number;
  total_tool_calls: number;
  average_candidate_count: number | null;
  no_op_runs: number;
  no_op_rate: number;
}

export interface SelectorMetricSnapshot {
  count: number;
  min: number | null;
  p50: number | null;
  p90: number | null;
  max: number | null;
  mean: number | null;
}

export interface SelectorPopulationSnapshot {
  count: number;
  metrics: Record<string, SelectorMetricSnapshot>;
  shares: Record<string, number>;
}

export interface SelectorFeatureSnapshot {
  strategy_signals: Record<string, number>;
  candidate_population: SelectorPopulationSnapshot;
  selected_population: SelectorPopulationSnapshot;
}

export interface SelectorRecentDiagnostic {
  task_id: string | null;
  task_name: string;
  status: string;
  completed_at: number;
  duration_seconds: number;
  run_classification: string;
  classification_reason: string;
  requested_strategy: string | null;
  strategy_used: string | null;
  strategy_selection_mode: string | null;
  strategy_selection_reason: string | null;
  strategy_fallback_reason: string | null;
  candidate_count: number | null;
  claimed_work_item_count: number | null;
  mutations: number | null;
  tool_calls_executed: number | null;
  strategy_selection_scores: Record<string, number>;
  selector_feature_snapshot: SelectorFeatureSnapshot;
  result_summary: string | null;
}

export interface SelectorFeatureRollupRow {
  task_name: string;
  run_classification: string;
  runs: number;
  snapshot_runs: number;
  candidate_metric_means: Record<string, number>;
  selected_metric_means: Record<string, number>;
  candidate_share_means: Record<string, number>;
  selected_share_means: Record<string, number>;
  strategy_signal_means: Record<string, number>;
}

export interface SelectorStatsResponse {
  generated_at: number;
  window_hours: number;
  run_limit: number;
  summary: SelectorStatsSummary;
  classification_breakdown: SelectorClassificationBreakdown[];
  outcome_rows: SelectorOutcomeRow[];
  feature_rollup_rows: SelectorFeatureRollupRow[];
  recent_runs: SelectorRecentDiagnostic[];
}

export interface CurationRun {
  run_id: string;
  task_id?: string | null;
  work_item_id?: string | null;
  frontier_key: string;
  context_fingerprint: string;
  planner_id?: string | null;
  provider_id?: string | null;
  model_id?: string | null;
  policy_version?: string;
  schema_version?: number;
  state: string;
  outcome?: string | null;
  plan_id?: string | null;
  rejection_codes?: string[];
  retry_reason?: string | null;
  budget_usage?: Record<string, unknown>;
  created_at?: string | null;
  terminalized_at?: string | null;
}

export interface CurationActionReceipt {
  run_id: string;
  action_id: string;
  operation: string;
  affected_ids: string[];
  status: string;
  before_token?: string | null;
  after_token?: string | null;
  mutation_event_id?: string | null;
  intent_hash?: string | null;
  error_code?: string | null;
  applied_at?: string | null;
  verified_at?: string | null;
}

export interface MutationHistoryEvent {
  id: string;
  operation: string;
  actor_kind: string;
  family?: string | null;
  provider_id?: string | null;
  reason_code?: string | null;
  status: string;
  curation_run_id?: string | null;
  action_id?: string | null;
  restores_event_id?: string | null;
  created_at?: string | null;
  receipt?: CurationActionReceipt | null;
}

export interface MutationHistoryListResponse {
  events: MutationHistoryEvent[];
  limit: number;
  offset: number;
  has_more: boolean;
  next_offset: number | null;
}

export interface RecordHistoryRevision {
  memory_id: string;
  role: string;
  before_snapshot?: unknown;
  after_snapshot?: unknown;
  before?: unknown;
  after?: unknown;
  before_exists: boolean;
  after_exists: boolean;
  before_token?: string | null;
  after_token?: string | null;
}

export interface LinkHistoryRevision {
  source_id: string;
  target_id: string;
  link_type: string;
  context?: unknown;
  before_context?: unknown;
  after_context?: unknown;
  before_exists: boolean;
  after_exists: boolean;
}

export interface MutationHistoryDetailResponse {
  event: MutationHistoryEvent;
  receipt: CurationActionReceipt | null;
  curation_run: CurationRun | null;
  records: RecordHistoryRevision[];
  links: LinkHistoryRevision[];
  truncated: boolean;
}

export interface MutationHistoryDiffResponse {
  event_id: string;
  records: RecordHistoryRevision[];
  links: LinkHistoryRevision[];
  truncated: boolean;
}

export interface Protection {
  memory_id: string;
  mode: string;
  reason: string;
  actor_id?: string | null;
  expires_at?: string | null;
  created_at?: string | null;
}

export interface ProtectionListResponse {
  memory_id: string;
  protections: Protection[];
}

export interface RestoreEligibilityResponse {
  event_id: string;
  eligible: boolean;
  operation: string | null;
  inverse_operation: string | null;
  risk: string | null;
  requires_confirmation: boolean;
  current_record_tokens: Record<string, string>;
  current_link_tokens: Record<string, string>;
  protections: Record<string, Protection[]>;
  conflict_code: string | null;
  conflict_reason: string | null;
}

export interface ProtectionMutationResponse {
  status: 'applied' | 'removed';
  memory_id: string;
  mode: string;
  protection?: Protection | null;
}

export interface RestoreRequestResponse {
  status: string;
  target_event_id: string;
  request_id: string | null;
  event_id: string | null;
  conflict_reason: string | null;
  conflict_details: Record<string, unknown>;
}

export type ManagementScope = 'global' | 'workspace';
export type NerdMetricsScope = ManagementScope;

export interface CommandBarResult {
  status?: string;
  [key: string]: unknown;
}

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!response.ok) {
    throw new ApiError(response.status, `Request failed: ${response.status}`);
  }
  return (await response.json()) as T;
}

function withQueryParams(path: string, params: Record<string, string | number | boolean | undefined>): string {
  const searchParams = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined) {
      continue;
    }
    searchParams.set(key, String(value));
  }
  const query = searchParams.toString();
  return query ? `${path}?${query}` : path;
}

export function fetchOverview(): Promise<OverviewResponse> {
  return requestJson<OverviewResponse>('/api/overview');
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export function searchMemories(params: {
  query: string;
  limit?: number;
  memory_type?: string;
  status?: string;
}): Promise<MemorySearchResponse> {
  return requestJson<MemorySearchResponse>('/api/memories/search', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export function fetchMemoryDetail(memoryId: string): Promise<MemoryDetailResponse> {
  return requestJson<MemoryDetailResponse>(`/api/memories/${memoryId}`);
}

export function recordThought(content: string): Promise<CommandBarResult> {
  return requestJson<CommandBarResult>('/api/record-thought', {
    method: 'POST',
    body: JSON.stringify({ content }),
  });
}

export function runAgent(taskName: string): Promise<CommandBarResult> {
  return requestJson<CommandBarResult>('/api/admin/agents/run', {
    method: 'POST',
    body: JSON.stringify({ task_name: taskName, force: false }),
  });
}

export function runAllAgents(): Promise<CommandBarResult> {
  return requestJson<CommandBarResult>('/api/admin/agents/run-all', {
    method: 'POST',
    body: JSON.stringify({ force: false }),
  });
}

export function fetchAIConversations(params: {
  limit?: number;
  task_name?: string;
  status?: string;
  scope?: ManagementScope;
  workspace_id?: string;
} = {}): Promise<AIConversationListResponse> {
  return requestJson<AIConversationListResponse>(withQueryParams('/api/ai-conversations', params), {
    method: 'POST',
  });
}

export function fetchLogs(params: {
  limit?: number;
  level?: string;
  q?: string;
  source?: string;
  logger_name?: string;
  scope?: ManagementScope;
  workspace_id?: string;
} = {}): Promise<{ logs: RecentLog[] }> {
  return requestJson<{ logs: RecentLog[] }>(withQueryParams('/api/logs', params), {
    method: 'POST',
  });
}

export function fetchLogSummary(params: {
  level?: string;
  q?: string;
  source?: string;
  logger_name?: string;
  scope?: ManagementScope;
  workspace_id?: string;
} = {}): Promise<RuntimeLogSummaryResponse> {
  return requestJson<RuntimeLogSummaryResponse>(withQueryParams('/api/logs/summary', params), {
    method: 'POST',
  });
}

export function fetchNerdMetrics(params: {
  scope?: NerdMetricsScope;
  workspace_id?: string;
  window_hours?: number;
  bucket_minutes?: number;
} = {}): Promise<NerdMetricsResponse> {
  return requestJson<NerdMetricsResponse>(withQueryParams('/api/metrics/nerd', params), {
    method: 'POST',
  });
}

export function fetchSelectorStats(params: {
  scope?: NerdMetricsScope;
  workspace_id?: string;
  window_hours?: number;
  limit?: number;
} = {}): Promise<SelectorStatsResponse> {
  return requestJson<SelectorStatsResponse>(withQueryParams('/api/selector-stats', params), {
    method: 'POST',
  });
}

export function fetchMutationHistory(params: {
  limit?: number;
  offset?: number;
  family?: string;
  operation?: string;
} = {}): Promise<MutationHistoryListResponse> {
  return requestJson<MutationHistoryListResponse>(withQueryParams('/api/mutation-history', params), {
    method: 'POST',
  });
}

export function fetchMutationHistoryDetail(eventId: string): Promise<MutationHistoryDetailResponse> {
  return requestJson<MutationHistoryDetailResponse>(`/api/mutation-history/${eventId}`);
}

export function fetchMutationHistoryDiff(eventId: string): Promise<MutationHistoryDiffResponse> {
  return requestJson<MutationHistoryDiffResponse>(`/api/mutation-history/${eventId}/diff`);
}

export function fetchRestoreEligibility(eventId: string): Promise<RestoreEligibilityResponse> {
  return requestJson<RestoreEligibilityResponse>(`/api/mutation-history/${eventId}/restore-eligibility`);
}

export function fetchProtections(memoryId: string): Promise<ProtectionListResponse> {
  return requestJson<ProtectionListResponse>(`/api/memories/${memoryId}/protections`);
}

export function setProtection(params: {
  memory_id: string;
  mode: string;
  reason: string;
  actor_id?: string;
}): Promise<ProtectionMutationResponse> {
  return requestJson<ProtectionMutationResponse>('/api/admin/protections', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export function removeProtection(params: {
  memory_id: string;
  mode: string;
}): Promise<ProtectionMutationResponse> {
  return requestJson<ProtectionMutationResponse>('/api/admin/protections/delete', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export function requestRestore(params: {
  event_id: string;
  expected_record_tokens: Record<string, string>;
  expected_link_tokens: Record<string, string>;
  reason: string;
  idempotency_key: string;
  confirmation: boolean;
}): Promise<RestoreRequestResponse> {
  return requestJson<RestoreRequestResponse>(`/api/mutation-history/${params.event_id}/restore`, {
    method: 'POST',
    body: JSON.stringify({
      expected_record_tokens: params.expected_record_tokens,
      expected_link_tokens: params.expected_link_tokens,
      reason: params.reason,
      idempotency_key: params.idempotency_key,
      confirmation: params.confirmation,
    }),
  });
}
