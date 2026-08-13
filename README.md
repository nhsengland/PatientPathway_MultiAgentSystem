# PathwayAgent

PathwayAgent is a research-oriented multi-agent system that turns a structured patient case into an auditable clinical plan and a resource-aware hospital journey. It is built as two LangGraph workflows with a strict handoff between clinical reasoning and operational scheduling.

> This project is intended for local research with synthetic or de-identified data. It is not a production clinical decision system.

## What the system does

1. **Clinical planning** identifies the patient's care needs, selects the relevant hospital services and clinical specialists, and combines their contributions into an MDT treatment plan.
2. **Resource planning** converts that approved plan into operational activities, proposes suitable resources, checks capacity and policy constraints, and produces a scheduled patient journey.

The stages are deliberately separate: resource availability can change the schedule, but it cannot silently rewrite the clinical plan.

## Multi-agent architecture

```mermaid
flowchart LR
    Input["Structured patient case"]

    subgraph Clinical["1 · Clinical planning graph"]
        Architect["Clinical Pathway<br/>Architect"]
        Services["Service<br/>Identification"]
        Specialists["Dynamic Specialist Team<br/>(parallel)"]
        Snapshot["Immutable MDT<br/>Review Snapshot"]
        Review["Route-local MDT Peer Review<br/>(parallel)"]
        Revise["Route-agent Revision<br/>(parallel)"]
        Integrators["Route-level MDT Integrators<br/>(one parallel call per route)"]
        Assemble["Deterministic Final-plan<br/>Assembly + Validation"]

        Architect --> Services --> Specialists --> Snapshot
        Snapshot --> Review --> Revise --> Integrators --> Assemble
    end

    Handoff["Frozen, hash-verified<br/>clinical handoff"]

    subgraph Resource["2 · Resource planning graph"]
        Duration["Duration Agents<br/>(parallel)"]
        Domains["Resource Domain Agents<br/>(parallel)"]
        Coordinator["Resource Plan<br/>Coordinator"]
        Solver["OR-Tools<br/>Scheduler"]
        Capacity["Site Manager<br/>+ Policy Guard"]
        Validate["Schedule<br/>Validation"]
        Explain["Explanation<br/>Agent"]

        Duration --> Domains --> Coordinator --> Solver
        Solver -->|capacity conflict| Capacity --> Solver
        Solver -->|feasible or final attempt| Validate --> Explain
    end

    Journey["Resource plan<br/>+ patient journey"]

    Input --> Architect
    Assemble --> Handoff --> Duration
    Explain --> Journey
    MCP["Read-only MCP<br/>resource context"] -.-> Duration
    MCP -.-> Domains
```

### Clinical planning agents

| Agent | Responsibility |
| --- | --- |
| Clinical Pathway Architect | Converts the patient case into phases, care needs, dependencies and possible pathway routes. |
| Service Identification Agent | Maps those needs to appropriate hospital services and selects accountable specialties. |
| Dynamic Specialist Team | Runs only the registry-selected clinical agents, in parallel, to propose specialty-specific activities and safety considerations. |
| MDT Peer Review | Reviews the immutable generation baseline by running every route-selected Clinical Agent once, in parallel, as a source-attributed reviewer. |
| Route-agent Revision | Runs every route-selected Clinical Agent once more, in parallel, to return its complete reviewed route-local replacement. |
| MDT Plan Integrator Agent | Runs independently once per route over final revised activities, resolves true duplicates, preserves lineage and produces a clinically justified partial order with explicit parallel groups. |

Structured validators then apply the final safety and semantic checks before producing the immutable clinical-to-resource handoff.

### Clinical scope and input contract

The clinical graph is designed around composable emergency-care archetypes rather than disease-specific code paths. It can frame undifferentiated emergency, acute medical, surgical, critical-care, observation, ambulatory, rehabilitation, discharge and supportive-care routes. The Architect must use exact active service names from the clinical registry, while activity permissions are derived from the selected agents' professional-role profiles.

The parser performs structural normalisation only. It does not add a service, procedure, pathology request or other clinical need because a diagnosis or keyword appears in the input. MDT peer review and route-agent revision are the clinical challenge-and-correction boundary; the Integrator cannot manufacture missing work.

Clinical inputs require a top-level `case_id` and `clinical_information_input` containing `clerking_information`, `patient_information`, `history_information`, `examination_information` and a non-empty `preliminary_diagnosis` array. The content may describe a different emergency presentation, but it must retain this schema. Coverage of a new specialty also depends on an active registry service, mapped agent and clinically governed professional-role profile; passing schema validation alone is not evidence of clinical correctness.

### Resource planning agents

| Agent group | Responsibility |
| --- | --- |
| Duration Agents | Estimate unconstrained activity duration from clinical information and resource evidence. |
| Resource Domain Agents | Propose candidates for beds, critical care, procedures and recovery, imaging, laboratories, workforce, pharmacy, transport and outpatient care. |
| Resource Plan Coordinator | Reconciles parallel domain proposals into scheduling requirements. |
| Site Manager Agent + Policy Guard | Reviews capacity-only conflicts and allows only policy-compliant replanning actions. |
| Explanation Agent | Explains the final schedule using the validated solver result. |

The agents propose and explain; deterministic components validate the handoff, enforce policy, solve the schedule with OR-Tools and verify the final result.

## Key design choices

- **Two canonical graphs:** the Python API, LangGraph Studio and optional A2A services use the same clinical and resource graph builders; the clinical notebook remains a standalone stage-inspection workflow.
- **Dynamic fan-out:** clinical specialists and resource agents are selected for the case and run concurrently rather than invoking every available agent.
- **Explicit boundary:** only a frozen, schema-versioned and hash-verified handoff crosses from clinical planning to resource planning.
- **One bounded MDT round:** peer review is followed by one complete route-agent revision, then immutable route-local integration; resource capacity conflicts use their own controlled replanning path.
- **Auditable data access:** resource agents use immutable scenario snapshots through a read-only MCP interface.

## Project layout

```text
pathway_agent/
├── clinical_plan/
│   ├── agents/             # One package per clinical Agent
│   ├── domain/             # Clinical contracts and deterministic policy
│   ├── graph/              # State, routing, builder and graph nodes only
│   └── infrastructure/     # Registry and external-data adapters
├── resource_management/
│   ├── agents/             # One package per resource Agent role
│   ├── domain/             # Scheduler, policy and resource contracts
│   ├── graph/              # LangGraph assembly and thin nodes only
│   ├── orchestration/      # Agent execution, MCP and result services
│   └── infrastructure/     # MCP, repositories and resource data
├── protocols/a2a/          # Optional stage-level A2A services
├── runtime/                # Checkpoints and runtime errors
├── shared/                 # LLM, validation and serialization utilities
└── integration.py          # End-to-end clinical → resource workflow

data/clinical_data/         # Clinical case JSON files; clinical_data1.json is the default
data/registries/            # Clinical service and specialist registries
data/resource_data/         # Synthetic hospital resource scenarios
docs/                       # Architecture, contracts, evaluation and limitations
notebooks/                  # Clinical and resource workflow examples
scripts/                    # Artifact preparation and maintenance commands
tests/                      # Contract, graph, integration and regression tests
```

Every executable Agent has the same local shape, so prompts and contracts can be
reviewed without opening its runtime implementation:

```text
agents/<agent_name>/
├── prompt.py               # System/correction prompts only
├── output_schema.py        # Structured LLM output contract
├── parser.py               # Response parsing and normalisation
├── validators.py           # Deterministic semantic checks
└── agent.py                # Agent execution facade
```

Cross-Agent contracts and runtime helpers live in the adjacent `_shared/`
package. `graph/` does not own LLM clients, repositories, MCP normalization or
result construction; resource-stage services for those concerns live in
`orchestration/`. See [project structure](docs/project_structure.md) for the
dependency rules and a fuller directory map.

## Installation

Create the environment for the first time:

```bash
conda env create -f environment.yml
conda activate pathway_agent
```

## Configuration

Clinical planning requires an LLM. Set the provider variables in your environment (a local `.env` file is optional), or inject an `LLMClient` through the application:

```dotenv
OPENAI_API_KEY=your-key
PATHWAY_AGENT_USE_LLM=1
```

The resource graph also provides `DETERMINISTIC_BASELINE` mode for reproducible scheduling without resource-planning LLM calls.

## Graph state and persistence

Each graph has separate typed input, internal-state and output schemas. Fan-out branches receive only the fields needed by that branch, while runtime dependencies such as LLM clients, repositories and schedulers stay outside checkpointed state.

Public API calls use a fresh in-memory checkpoint saver by default. This keeps one-shot runs isolated and prevents random thread IDs from accumulating in local SQLite databases. For a resumable run, pass an explicit saver through the API's `checkpointer` argument; the opt-in SQLite factories are available in `pathway_agent.runtime`. Durable checkpoint retention remains the caller's responsibility.

## Notebooks

- `notebooks/clinical_plan.ipynb` starts with `data/clinical_data/clinical_data1.json` and exports the frozen handoff.
- `notebooks/resource_management_plan.ipynb` consumes that handoff and runs resource planning.

## A2A and MCP

A2A is available as an optional stage-level interface for running the complete clinical and resource graphs as separate services. MCP is used as a read-only interface to validated resource snapshots and planning context. Local Python calls do not need to deploy separate A2A services.

## Verification

Run the complete regression and static checks from the project environment:

```bash
pytest -q
ruff check pathway_agent tests
ruff format --check pathway_agent tests
```

More detail is available in [architecture](docs/architecture.md), [contracts](docs/contracts.md), [evaluation](docs/evaluation.md), [case selection](docs/case_selection.md) and [limitations](docs/limitations.md).
