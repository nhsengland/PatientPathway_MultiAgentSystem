# Evaluation

Evaluate each agent stage separately against clinician-reviewed cases:

1. care-need recall and phase/option completeness against a clinician-reviewed pathway frame;
2. exact valid service-code rate and service selection precision/recall;
3. required/conditional activation-condition accuracy across frame, service, activity, path and resource requirements;
4. semantic MSC/TFC deduplication without loss of distinct clinical capabilities;
5. mapped-agent validity and representation of every selected service;
6. service-selected Agent ownership, lead selection and deterministic team derivation;
7. SpecialistContribution schema validity, actual treatment execution and lifecycle completeness;
8. appropriate patient/representative participation, consent/capacity, education and self-management detail;
9. preservation of shared and option-specific activities across meaningful treatment alternatives;
10. cross-stage consistency between planned activities and enabling services/agents;
11. PathwayCoverageAuditAgent finding/correction quality and integrator duplicate/conflict accuracy;
12. final clinician-review burden and clinically important omission or over-treatment rate.

Maintain at least 20 clinician-reviewed gold cases spanning surgery, acute medicine, critical care, diagnostic uncertainty, non-procedural treatment, discharge focus and multiple options, including allergy, renal impairment, refusal and intra-procedural plan-change scenarios.

Always record the model version, agent prompt version, registry version and structured outputs used for an evaluation run.

## Resource-management evaluation

Resource-planning experiments use immutable scenario snapshots and record the
clinical-plan hash, scenario/snapshot IDs, planning anchor, solver version,
seed, objective vector, conflict certificate, MCP calls, Site Manager actions,
prompt hashes, token use, and wall-clock duration.

Compare four reproducible systems:

1. deterministic solver baseline (no prompt reasoning);
2. prompt domain agents plus deterministic solver;
3. complete prompt multi-agent system without Site Manager rebalancing;
4. the full duration/domain/coordinator/Site Manager/explanation system.

Run a separate duration ablation with identical frozen activities and snapshots:

1. ClinicalAgent duration only;
2. intrinsic resource-reference duration only;
3. ClinicalAgent plus classified MCP evidence.

The duration gold set records clinician-reviewed minutes per occurrence rather
than flattened episode totals. Report MAE, median absolute error, unresolved
rate, rationale/evidence correctness, and contamination by queue, turnaround,
transport, recovery, resource hold, or bed dwell. The contamination target is
zero.

Report:

- feasible-plan and full-journey completion rates;
- hard-constraint violations (the required value is zero);
- clinical-deadline breaches;
- readiness, queue, service, and result-turnaround waiting time;
- total length of stay and number of physical transfers;
- outlier placements and cross-cover;
- utilization by resource domain;
- flex/overtime/equipment/staff/background-block actions;
- schedule churn after a resource event;
- solver and end-to-end latency, memory, and byte-level determinism.
- prompt token use, per-agent latency, total latency, and repeated-run variance;
- duration MAE/MedAE, unresolved rate, evidence correctness, and wait/capacity
  contamination rate.

The required scenario families are `tiny_golden`, `baseline_dgh_7d`,
`pressure_dgh_7d`, `unsat_dgh_7d`, and `event_replan_dgh_7d`, plus fail-closed
fixtures for cross-model state, stale snapshots, missing calendars, and
unmapped codes. CI uses structured LLM stubs and never makes live-model output
a pass condition. Live research runs must pin model and prompt versions and
report variance over repeated seeds.

For solver replay, freeze the typed duration decisions, domain contributions,
the persisted `solver_candidate_proposals`, MCP call hashes, and prompt-agent
outputs. Re-running `GlobalScheduleSolver`
from those artifacts must produce byte-identical canonical solver output for
the same solver version, seed, snapshot, and configuration hash. The executable
checks are `verify_fixed_agent_artifact_solver_replay` (no LLM or MCP call
during replay) and `summarise_repeated_run_variance` (population variance for
latency, tokens, feasibility, and hard-constraint violations).
