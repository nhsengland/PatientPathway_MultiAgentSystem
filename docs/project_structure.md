# Project structure

The repository is organized first by planning stage, then by responsibility.
The clinical and resource graphs are separate applications joined only by the
frozen clinical handoff.

```text
pathway_agent/
├── clinical_plan/
│   ├── agents/
│   │   ├── _shared/
│   │   ├── clinical_agent/
│   │   ├── pathway_architect/
│   │   ├── service_identification/
│   │   ├── pathway_coverage_audit/
│   │   └── mdt_plan_integrator/
│   ├── domain/
│   ├── graph/{builder.py,routing.py,state.py,nodes/}
│   └── infrastructure/
├── resource_management/
│   ├── agents/
│   │   ├── _shared/
│   │   ├── activity_duration/
│   │   ├── resource_domain/
│   │   ├── plan_coordinator/
│   │   ├── site_manager/
│   │   └── plan_explanation/
│   ├── domain/
│   ├── graph/{builder.py,routing.py,state.py,nodes/}
│   ├── orchestration/
│   └── infrastructure/
├── protocols/a2a/
├── runtime/
└── shared/
```

## Agent package contract

Each executable Agent package contains these review boundaries:

- `prompt.py`: prompt text and prompt versions;
- `output_schema.py`: the structured response contract;
- `parser.py`: decoding and structural normalization;
- `validators.py`: deterministic semantic and grounding rules;
- `agent.py`: the smallest useful execution facade.

An Agent may add a narrowly named support module when its domain logic warrants
one. Shared schemas or execution machinery belong in the stage-local `_shared/`
package rather than being copied between Agents. Package `__init__.py` files are
public facades; callers should not depend on historical flat module paths.

## Graph and orchestration contract

`graph/` is deliberately framework-shaped. Its root contains only the builder,
typed state and routing; `nodes/` contains the operations attached to graph
nodes. A graph node should validate the required state slice, delegate work and
return a state update.

Resource planning needs more execution coordination than the clinical graph.
That code lives in `resource_management/orchestration/`:

```text
orchestration/
├── engine.py               # Dependency facade used by graph nodes
├── duration_planning.py    # Duration Agent fan-out
├── resource_planning.py    # Domain Agent fan-out and coordination
├── plan_review.py          # Site review and explanations
├── agent_execution.py      # Bounded calls and typed failure traces
├── mcp_support.py          # Immutable MCP identity/evidence handling
├── proposal_support.py     # Agent-output to proposal conversion
└── result_support.py       # Stable result identities and statuses
```

These services are process-local dependencies. They must not be inserted into
checkpointed graph state.

## Dependency direction

```text
public API / protocols
        ↓
      graph  →  orchestration  →  agents
        ↓             ↓             ↓
      domain  ←──── domain      stage _shared
        ↑             ↓
        └──── infrastructure adapters
```

Domain models and policy do not import LangGraph. Infrastructure adapters do
not decide clinical intent. Resource orchestration may invoke Agents and
infrastructure interfaces, while `graph/` remains the only layer that defines
LangGraph state transitions.

The structure tests in `tests/test_project_structure.py` enforce Agent package
shape, current import paths, graph ownership and reviewable module size.
