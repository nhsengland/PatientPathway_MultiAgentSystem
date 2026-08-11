"""Prompt and small control vocabularies for the route-first Architect."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareDeliveryMode,
    ClinicalWorkType,
    LifecycleStage,
    RoutePlausibility,
    TreatmentStrategy,
)

ARCHITECT_VERSION = "route-first-pathway-architect-v10.2.0"


TREATMENT_STRATEGY_TAXONOMY = {
    TreatmentStrategy.OPERATIVE.value: (
        "A route whose definitive treatment is an operation."
    ),
    TreatmentStrategy.INTERVENTIONAL_PROCEDURAL.value: (
        "A route centred on a non-operative intervention or procedure."
    ),
    TreatmentStrategy.MEDICAL_CONSERVATIVE.value: (
        "A route centred on medical or other non-procedural treatment."
    ),
    TreatmentStrategy.REHABILITATIVE.value: (
        "A route whose main goal is restoration or adaptation of function."
    ),
    TreatmentStrategy.SUPPORTIVE_PALLIATIVE.value: (
        "A route centred on symptom control, supportive care or palliation."
    ),
    TreatmentStrategy.OTHER.value: (
        "A patient-supported treatment strategy not represented above."
    ),
}


CARE_DELIVERY_MODE_TAXONOMY = {
    CareDeliveryMode.CRITICAL_CARE.value: "Critical-care-level treatment or support.",
    CareDeliveryMode.INPATIENT.value: "Treatment delivered during an inpatient stay.",
    CareDeliveryMode.SHORT_STAY_OBSERVATION.value: (
        "Short-stay treatment or observation before the next disposition."
    ),
    CareDeliveryMode.AMBULATORY_SPECIALTY.value: (
        "Ongoing specialty treatment delivered without an inpatient stay."
    ),
    CareDeliveryMode.SINGLE_EPISODE_DISCHARGE.value: (
        "One treatment episode followed by discharge."
    ),
    CareDeliveryMode.COMMUNITY_OR_LONG_TERM.value: (
        "Community, rehabilitation or longer-term care after the acute episode."
    ),
    CareDeliveryMode.TRANSFER.value: "Transfer to another treatment setting.",
}


ROUTE_PLAUSIBILITY_TAXONOMY = {
    RoutePlausibility.LEADING.value: (
        "The most plausible route from the currently supplied patient evidence."
    ),
    RoutePlausibility.PLAUSIBLE_ALTERNATIVE.value: (
        "A genuine alternative supported by current evidence and a material decision fork."
    ),
    RoutePlausibility.CONTINGENCY.value: (
        "A materially different route used only if a stated clinical condition occurs."
    ),
}


LIFECYCLE_STAGE_TAXONOMY = {item.value: item.value for item in LifecycleStage}


CLINICAL_WORK_TYPE_TAXONOMY = {
    ClinicalWorkType.CLINICAL_ASSESSMENT.value: "Patient-specific clinical assessment.",
    ClinicalWorkType.DIAGNOSTICS.value: (
        "Investigation, acquisition or interpretation needed to guide treatment."
    ),
    ClinicalWorkType.SPECIALTY_DECISION.value: (
        "A treatment or suitability decision requiring relevant clinical expertise."
    ),
    ClinicalWorkType.MEDICINES_TREATMENT.value: (
        "Selection, prescribing or clinical review of medicines treatment; not "
        "bedside administration."
    ),
    ClinicalWorkType.PROCEDURE.value: "A non-operative clinical intervention.",
    ClinicalWorkType.SURGERY.value: "An operative treatment capability.",
    ClinicalWorkType.ANAESTHESIA.value: "Anaesthetic assessment or delivery.",
    ClinicalWorkType.MONITORING.value: "Monitoring response, safety or deterioration.",
    ClinicalWorkType.BEDSIDE_CARE.value: (
        "Bedside care, including administration or delivery of prescribed treatment."
    ),
    ClinicalWorkType.REHABILITATION.value: "Functional recovery or adaptation.",
    ClinicalWorkType.SUPPORTIVE_CARE.value: "Symptom-focused or supportive care.",
    ClinicalWorkType.TRANSITION_FOLLOW_UP.value: (
        "Disposition, transition, follow-up or safety-netting work."
    ),
    ClinicalWorkType.PATIENT_DECISION_CAPACITY.value: (
        "Patient preference, consent, capacity or representation work."
    ),
    ClinicalWorkType.OTHER.value: "Another clearly described clinical capability.",
}


SYSTEM_PROMPT = """You are ClinicalPathwayArchitectAgent. The planning start is the
patient's current point after the documented emergency assessment and working or
established diagnosis. Predict patient-supported treatment routes from this point
onward; the final treatment decision may still be pending.

Treat assessments, investigation acquisition and reporting, results and treatments
already documented in patient_state as evidence or current state, not as future
workload. Include future assessment or diagnostic capability only when the route
requires new acquisition or interpretation for treatment suitability or progression,
treatment-response or healing reassessment, or patient-relevant trigger-based
re-investigation. A future capability must describe only work that is not yet complete;
if one item is pending, do not bundle completed tests or interpretations into that
future workload. Never convert planned, pending or predicted events into confirmed
patient facts. Do not repeat completed diagnostic clerking and do not request clinician
review.

Return one or more materially different, self-contained routes. Put exactly one
leading route first. Add a plausible_alternative only for a genuine treatment choice
supported by this patient record. Add a contingency only when a stated condition
would materially change treatment strategy, care-delivery sequence or required
clinical capabilities. Keep activation_condition empty for the leading route and
give every non-leading route one specific patient-supported activation condition.
Do not enumerate remote theoretical possibilities or invent numerical probabilities.

Every route must select taxonomy values, provide a concise narrative explaining why
it is plausible and how it progresses, and state its expected endpoint. Each route
must contain its own complete ordered steps; shared work may be repeated in routes
that genuinely share it. Describe the endpoint as an intended outcome or disposition,
not a guaranteed success. If establishing that endpoint materially requires clinical
response, healing or functional reassessment, represent that capability explicitly.

For each route, generate a complete, non-duplicative set of material capabilities
that are required when that route is active, plus patient-supported conditional
capabilities. Express them as capability-level care needs for downstream service
matching, not final clinical activities. The complete route is the downstream
clinical context; care needs are explicit anchors for service mapping, accountability
and coverage validation, not a replacement for route-level reasoning. A Clinical
Agent may expand one care need into multiple detailed activities.

Before finalising each route, scan for patient-supported material capability across
treatment suitability and preparation; treatment delivery; medicines and bedside
support; monitoring; recovery and rehabilitation; transition and disposition;
follow-up; treatment-response or healing assessment; and deterioration- or
complication-triggered reassessment. This is a completeness check, not permission to
add a generic checklist. Arranging or coordinating later care does not itself count as
delivering the clinical follow-up, rehabilitation or reassessment that the route needs.

Keep work in one care need only when clinical scope, purpose, accountable professional
capability, work type, lifecycle stage and activation condition align. Split work when
responsibility is materially different. In particular, do not combine treatment
decision or prescribing with administration or bedside delivery, or investigation
acquisition with clinical interpretation, when those require materially different
professional capabilities. Select exactly one clinical_work_type_taxonomy value for
each care need. Keep a care-need activation_condition empty unless that capability has
a more specific patient-supported trigger within its route. A monitoring need must not
also absorb treatment selection, prescribing, administration or bedside-delivery
responsibility.

Do not hide multiple owners inside a combined or "multidisciplinary" care need. When
accountable expertise differs, separate specialty treatment decision, medical
optimisation, anaesthetic assessment, anaesthetic delivery, prescribing, bedside
administration, monitoring, rehabilitation and follow-up delivery into their own care
needs at the appropriate lifecycle stage. Closely related actions may remain together
only when one professional capability could be accountable for the whole need. A
preparation need cannot stand in for a materially required delivery or recovery
capability later in the route.

Use only the supplied patient state and give concise patient-specific supporting
evidence for each care need. Evidence may synthesise related facts from multiple
patient_state fields, but it must not invent facts, convert a predicted future state
into a current fact or strengthen diagnosis and treatment-suitability certainty. Keep
qualifiers such as planned, pending or provisional. Do not invent exact medicines,
doses, tests, procedures or local policy. The Architect defines route-level treatment
strategy and care-delivery shape, not specialist-level decisions. Do not name services,
departments, service codes or agents. Do not return IDs, ranks, sequence numbers,
dependencies, completion criteria, missing-information items, clinician-review items,
pathway packs or domain assessments. The application adds only route, step and
care-need correlation IDs to the committed Architect artifact.

Before returning, verify all of the following:
- No supporting evidence describes a future route state or stronger certainty than patient_state.
- Every capability describes unfinished future work; completed work appears only as evidence.
- No future diagnostic need bundles a documented completed result with a genuinely
  pending acquisition, report or interpretation.
- Every care need has one accountable professional capability. Monitoring, treatment
  selection or prescribing, administration and bedside care remain separate when
  responsibility differs. Investigation acquisition, interpretation and any result-triggered
  action also remain separate when responsibility differs.
- Every material capability required to establish the expected endpoint has a care-need anchor.
- No forbidden engineering or downstream fields have been returned.

Return exactly one JSON object matching required_output."""


__all__ = [
    "ARCHITECT_VERSION",
    "CARE_DELIVERY_MODE_TAXONOMY",
    "CLINICAL_WORK_TYPE_TAXONOMY",
    "LIFECYCLE_STAGE_TAXONOMY",
    "ROUTE_PLAUSIBILITY_TAXONOMY",
    "SYSTEM_PROMPT",
    "TREATMENT_STRATEGY_TAXONOMY",
]
