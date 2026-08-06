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
        Audit["Pathway Coverage<br/>Audit"]
        Correction["Targeted<br/>Correction"]
        MDT["MDT Plan<br/>Integrator"]

        Architect --> Services --> Specialists --> Audit
        Audit -->|passed| MDT
        Audit -->|blocking gap| Correction --> Architect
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
    MDT --> Handoff --> Duration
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
| Pathway Coverage Audit Agent | Checks coverage and consistency; unresolved gaps enter a bounded, targeted correction loop. |
| MDT Plan Integrator Agent | Reconciles specialist contributions into one coherent treatment plan. |

Structured validators then apply the final safety and semantic checks before producing the immutable clinical-to-resource handoff.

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

- **Two canonical graphs:** the Python API, notebooks, LangGraph Studio and optional A2A services all use the same clinical and resource graph builders.
- **Dynamic fan-out:** clinical specialists and resource agents are selected for the case and run concurrently rather than invoking every available agent.
- **Explicit boundary:** only a frozen, schema-versioned and hash-verified handoff crosses from clinical planning to resource planning.
- **Bounded correction:** clinical coverage gaps and resource capacity conflicts can trigger controlled retries, with terminal failures kept visible.
- **Auditable data access:** resource agents use immutable scenario snapshots through a read-only MCP interface.

## Project layout

```text
pathway_agent/
├── clinical_plan/          # Clinical agents, graph, domain models and API
├── resource_management/    # Resource agents, graph, scheduler, data and MCP
├── protocols/a2a/          # Optional stage-level A2A services
├── runtime/                # Checkpoints and runtime errors
├── shared/                 # LLM, validation and serialization utilities
└── integration.py          # End-to-end clinical → resource workflow

data/clinical_data/         # Clinical case JSON files; clinical_data1.json is the default
data/registries/            # Clinical service and specialist registries
data/resource_data/         # Synthetic hospital resource scenarios
notebooks/                  # Clinical and resource workflow examples
```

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

## Notebooks

- `notebooks/clinical_plan.ipynb` starts with `data/clinical_data/clinical_data1.json` and exports the frozen handoff.
- `notebooks/resource_management_plan.ipynb` consumes that handoff and runs resource planning.

## A2A and MCP

A2A is available as an optional stage-level interface for running the complete clinical and resource graphs as separate services. MCP is used as a read-only interface to validated resource snapshots and planning context. Local Python calls do not need to deploy separate A2A services.
