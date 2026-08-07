# Contracts and registries

The authoritative output example for each agent is the `REQUIRED_OUTPUT` constant beside that agent's `SYSTEM_PROMPT`.

## ClinicalPathwayArchitectAgent

Returns `ClinicalPathwayFrame`: care context, one primary archetype, composable modules, a status assessment for every activated pathway domain, supported treatment options, ordered phases and atomic care needs. Every need declares domains, lifecycle stage, expected activity types and one accountable owner type.

## ServiceIdentificationAgent

Maps framed care needs to exact services and registry-mapped accountable Agents. Every selected service includes `covers_need_ids` and `agent_assignments`; the result includes one `domain_coverage_assessment` per pathway domain.

## ClinicalAgent

Returns `SpecialistContribution` with exactly one coverage assessment per assigned care need and mandatory specialty domain. Every activity includes care need/domain, semantic scope, accountability, source specificity, phase/option, decision/activation state, completion/monitoring/escalation and typed detail.

Every activity also carries one common `activity_duration` object alongside, not
inside, its typed `activity_detail`. It records `estimated`, `not_applicable` or
`unknown` intrinsic duration, whole minutes per occurrence, and a known fixed
occurrence count when available. It excludes resource and queue delays and is not
flattened into a total duration. `estimation_rationale` is mandatory and explains
the resource-independent clinical estimate or why it is unknown/not applicable.

## PathwayCoverageAuditAgent

Returns one global assessment per pathway domain and selected Agent plus evidence-backed findings. It may route a correction to Architect, ServiceIdentification or selected ClinicalAgents. At most three audits and two corrections are allowed.

## MDTPlanIntegratorAgent

Returns exact included activity IDs, explicit duplicate decisions, conflicts, patient/MDT summaries, and
readable treatment, monitoring, follow-up, and clinician-review sections. It also returns one or more
`treatment_paths`; each path references exact included activity IDs so clinically meaningful alternatives
are preserved instead of being collapsed into one plan. It cannot create or rewrite activities.
The plan's downstream clinical requirements aggregate patient support and communication/consent support without allocating resources.

## FinalPlanValidator

Returns deterministic checks for audited activity provenance, unexplained activity loss, care-need preservation, path activation, activity-grounded narrative and Audit-item preservation. It makes no LLM call.

## FrozenClinicalPlanHandoffV7

The only operational interface between stages. It contains a pseudonymous case
ID, canonical plan hash, authoritative route graph, stable activities,
structured conditions, typed temporal edges, selected-service priority
provenance, clinical placement envelopes, unresolved-field markers, and the
semantic-validation digest. It contains no `PatientState` and is marked
`simulation_auto_frozen` and `simulation_only=true`.

Each frozen activity preserves `activity_duration`. `clinical_window` describes
only the allowed time window; the Phase-2 compiler reads `activity_duration`
directly. Repeated or open-ended occurrences remain structured and are
configuration-blocked until repeated-interval solver support exists; a
recurrence pattern is preserved but never used to silently schedule only one
occurrence.

## ResourcePlanningResult

The strict Pydantic-v2 Phase 2 result contains exactly one
`OperationalDurationDecision` and one disposition per handoff activity, the
immutable scenario/snapshot identity, schedule entries, resource allocations,
wait decomposition, domain contributions, typed MCP/agent traces, prompt/model/
profile configuration hash, conflict certificate, authorized Site Manager
actions, the exact typed `solver_candidate_proposals` artifact used by the
final solve, solver provenance, and canonical Patient Journey. Every entry has a
non-empty `scheduling_rationale` and its exact `duration_decision_id`. A
grounded `ResultTurnaroundEstimate` is projected independently and never
extends the execution interval or a resource-occupancy interval.
Expected infeasibility is represented by `ResourcePlanningStatus`; it is not a
request to change the clinical plan.

The breaking input/output schema version is `7.0.0`. It is intentionally not
silently compatible with older output. Clinical contributions and plans remain
clinician-review drafts; operational auto-freezing is simulation-only.

## Clinical registry

Runtime registry access is implemented in
`pathway_agent/clinical_plan/infrastructure/clinical_registry.py`.

The runtime consumes exact canonical fields from its reviewed registries:

- service mappings define codes, names, mapped agents, bundle rules and routing state;
- agent records define role, specialty, capabilities, scope, limitations and state;
- MDT bundles define their exact member-agent IDs and state;
- service metadata defines capability, care-phase, archetype and owner-role tags.

There is no fuzzy code/name matching, old-field fallback or code repair.
Metadata overlap only produces a high-recall shortlist; the model must still
select exact catalog values. Exact MSC parent relationships define equivalent
TFC capability keys, and duplicate equivalent selections are rejected.

Validate registry assets with:

```bash
python3 -m pathway_agent.clinical_plan.infrastructure.registry_validator
```
