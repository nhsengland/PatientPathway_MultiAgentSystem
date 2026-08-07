# Limitations

- All reasoning stages require an LLM client; there is no offline clinical fallback.
- A metadata-ranked shortlist reduces routine service prompt size, but the complete active catalog remains in context for fallback and correction.
- Registry validation guarantees legal codes and identities, not clinically correct selection.
- ServiceIdentification has one correction attempt for invalid registry/schema output. Global Audit permits at most two targeted clinical corrections; a third blocking audit stops before integration.
- Team hierarchy is derived from ServiceIdentification assignments rather than a second probabilistic selection.
- PathwayCoverageAuditAgent includes safety review but is not final clinical approval or a substitute for deterministic medication/guideline knowledge bases.
- The input contract requires the structured case format demonstrated in `data/examples/` and a non-empty `preliminary_diagnosis` array.
- Local pathway/specialty packs are marked as requiring local clinical-governance approval; this repository does not itself certify them as production clinical guidance.
- Exact drug, dose, route, duration or fluid orders require supplied versioned local protocol/formulary context and responsible clinician confirmation.
- Schema 7.0.0 intentionally rejects older handoffs and the removed pre-written treatment-plan input field; missing duration rationales are never fabricated.
- Resource allocations, capacity transformations, waiting times and Patient Journeys are simulation outputs over `DGH_AUTONOMOUS_SIM_V1`; they do not book or alter a real hospital system.
- Fixed-repeat and open-ended activity counts are preserved and explicitly
  configuration-blocked until the solver supports repeated intervals, even
  when a structured recurrence pattern is present; they are never flattened
  into one duration or silently scheduled once.
- Synthetic theatre, imaging, laboratory, staffing and flex-capacity assumptions must not be interpreted as measurements of an NHS organisation.
- The runtime uses a single-process SQLite-v3 transaction model. A real multi-site or multi-process deployment would require an authenticated operational data source, governance controls and a production database.
- The declared OR-Tools dependency is required for CP-SAT runs. The deterministic fallback exists for constrained test environments and must be reported as a separate solver backend.
- Prompt multi-agent mode fails closed when an LLM is missing or returns two invalid structured outputs. `DETERMINISTIC_BASELINE` is an explicit test/ablation mode, not a multi-agent substitute.
