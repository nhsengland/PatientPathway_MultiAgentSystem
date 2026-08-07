# Architecture

The application is split into two independently executable stages. Phase 1
freezes the clinical intent; Phase 2 realizes that intent against a versioned
hospital-resource simulation. Deterministic code validates references, solves
the schedule, guards operational actions, and commits the result. It never
infers or changes clinical treatment.

```text
PatientState
  → ClinicalPathwayArchitectAgent: frame modules, phases, options and care needs without selecting codes
  → ServiceIdentificationAgent: map care needs to exact services and accountable mapped Agents
  → Specialty ClinicalAgent × N: cover assigned care needs with typed, auditable activities
  → PathwayCoverageAuditAgent: globally review pathway, services, every contribution and safety; up to three audits
  → MDTPlanIntegratorAgent: assemble frame phases/options, preserve conditional paths, identify duplicates/conflicts
  → FinalPlanValidator: deterministically reject activity loss, rewriting, trigger drift and ungrounded narrative
```

Local code has a narrow guardrail role:

- copy/type-check canonical patient fields;
- reject the removed pre-written plan field at the schema boundary;
- reject service codes and agent IDs not present in the registry;
- rank a 20–40 candidate service shortlist using reviewed metadata while retaining the full catalog as fallback;
- retry invalid service schema/registry output once, separately from the one permitted coverage-review correction;
- require explicit `coverage_gaps` for any unmapped active need;
- derive a non-empty, uniquely ranked team with one lead directly from service assignments;
- require one coverage assessment for every ClinicalAgent-assigned care need;
- parse strict controlled activities with decision/activation state, completion criteria and typed details;
- reject conditional activities in active paths and keep conditional resource needs separate;
- reject Audit/integration references to unknown IDs;
- validate final dataclass contracts.

These checks do not make clinical decisions or silently repair agent output.

## Source boundaries

Both planning stages use the same ownership rules:

- `agents/<agent_name>/` owns prompts, output schemas, parsing, validation and
  the executable Agent facade for one role;
- `domain/` owns framework-independent clinical or operational contracts and
  deterministic policy;
- `graph/` owns only typed state, routing, graph construction and thin nodes;
- `infrastructure/` owns external data, MCP and persistence adapters;
- resource `orchestration/` coordinates Agent calls and converts their outputs
  for graph nodes without becoming part of checkpointed state.

The dependency direction is from graph/orchestration toward Agents, domain and
infrastructure interfaces. Domain code does not import LangGraph. Runtime
clients, repositories, schedulers and MCP services are injected dependencies,
not fields in `ResourceGraphState` or `ClinicalGraphState`.

## Phase boundary

Phase 1 emits a schema-v7 `FrozenClinicalPlanHandoffV7`. It is the only supported
input to resource planning. The clinician-facing
`clinical_requirements_for_next_layer` summary remains display-only and is not
an operational interface.

The frozen handoff contains:

- authoritative clinical route graphs and typed temporal edges;
- active, inactive-conditional, and informational activities;
- structured condition identifiers and their current state;
- priorities and their selected-service provenance;
- intrinsic duration per occurrence and explicit occurrence-count metadata;
- clinical placement envelopes (care level and hard/preferred/forbidden
  capabilities), without choosing a physical ward;
- a pseudonymous case identifier, planning anchor, canonical source-plan hash,
  and semantic-validation digest.

Phase 2 may choose resources, locations, times, transfers, and authorized
capacity transformations. It may not add or remove clinical activities, change
clinical priorities or deadlines, interpret free-text condition triggers, or
request a clinical replan.

## Autonomous resource-management flow

```text
FrozenClinicalPlanHandoff
  → HandoffValidator
  → run-bound ReadOnlyPlanningMCPService
  → UnconstrainedDurationAgent × responsible clinical profile
  → OperationalPathwayCompiler
  → prompt domain agents (bed, critical care, procedure/recovery,
                 imaging, laboratory, workforce/monitoring,
                 pharmacy, transport and outpatient)
  → ResourcePlanCoordinatorAgent
  → GlobalScheduleSolver (OR-Tools CP-SAT)
  → ScheduleValidator
  → SiteManagerAgent → PolicyGuard ↺ re-solve (maximum three rounds)
  → ResourcePlanExplanationAgent (locked solver facts)
  → PatientJourneyProjector
  → atomic SimulationStateRepository commit
```

Every physical ward is a separate stateful resource pool and is checked by the
deterministic `WardPoolEvaluator`. The clinical responsible service
and the physical ward are deliberately decoupled: a compatible outlier ward,
specialty outreach, or portable monitoring can be used only when the frozen
placement envelope permits it.

The Site Manager can only select actions present in the scenario action
catalog. Those actions conserve beds, staff, and equipment and can move only
anonymous background-demand blocks that are explicitly marked movable and
capability-compatible. There is no runtime human approval gate and no
`ClinicalReplanRequest`; an unresolved conflict becomes a typed deferred or
unschedulable result.

## Time, solver, and state

The default simulation uses 672 end-exclusive 15-minute slots over seven days.
Internally all instants are UTC-aware; `Europe/London` is a display timezone.
Duration and earliest start round upward, latest finish rounds downward, and
work outside the horizon is deferred rather than truncated.

The solver enforces resource capacity, patient non-overlap, precedence,
clinical placement capabilities, staffed beds, and atomic
theatre/anaesthesia/team/PACU/downstream-bed bundles. It optimizes
lexicographically: hard feasibility, clinical deadline breach, patient
wait/length of stay, transfers/outliers, disruption, then utilization balance.

Resource MCP operations are read-only. The public service never calls
`ResourceScenarioLoader` directly. A run-bound MCP context enforces the frozen
clinical hash plus scenario/snapshot/hospital-model identity and records
request/response hashes. The run-bound MCP server exposes the eight generic
resource tools plus clinical-activity context and classified duration-evidence
tools; no patient handoff, path, SQL, or write operation is accepted remotely.
A single SQLite-v3 repository writer
uses snapshot-version checks, idempotency keys, an immutable event log, and one
atomic transaction for the schedule, MCP traces, and prompt-agent traces.

Time semantics are intentionally disjoint: the ClinicalAgent estimate,
evidence-fused unconstrained execution duration, each resource occupancy
interval, queue/turnaround/transport time, and final solver calendar interval
are separate values. Resource occupancy never overrides execution duration.
The grounded p50 result-turnaround estimate is projected after execution and
does not extend the solver interval. Unknown duration never becomes an
implicit 15-minute interval.
