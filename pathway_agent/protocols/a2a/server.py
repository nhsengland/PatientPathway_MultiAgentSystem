"""Single CLI entrypoint for the clinical and resource A2A 1.0 services."""

from __future__ import annotations

import argparse
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import create_agent_card_routes, create_rest_routes
from a2a.server.tasks import DatabaseTaskStore
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.applications import Starlette

from pathway_agent.protocols.a2a.cards import (
    clinical_agent_card,
    resource_agent_card,
)
from pathway_agent.protocols.a2a.executors import (
    ClinicalGraphExecutor,
    ResourceGraphExecutor,
)
from pathway_agent.runtime.checkpoints import A2A_TASK_ROOT


def create_a2a_app(
    stage: str,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    task_database: Path | None = None,
) -> Starlette:
    if stage not in {"clinical", "resource"}:
        raise ValueError("stage must be 'clinical' or 'resource'")
    selected_port = port or (8101 if stage == "clinical" else 8102)
    base_url = f"http://{host}:{selected_port}"
    card = (
        clinical_agent_card(base_url)
        if stage == "clinical"
        else resource_agent_card(base_url)
    )
    executor = (
        ClinicalGraphExecutor() if stage == "clinical" else ResourceGraphExecutor()
    )
    database = task_database or A2A_TASK_ROOT / f"{stage}-tasks.sqlite3"
    database.parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
    store = DatabaseTaskStore(engine)
    handler = DefaultRequestHandlerV2(executor, store, card)
    routes = [
        *create_agent_card_routes(card),
        *(
            route
            for route in create_rest_routes(
                handler,
                enable_v0_3_compat=False,
            )
            if "pushNotificationConfigs" not in getattr(route, "path", "")
            and getattr(route, "path", "") != "/extendedAgentCard"
            and getattr(route, "path", "") != "/{tenant}"
        ),
    ]

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        await store.initialize()
        yield
        await handler.aclose()
        await engine.dispose()

    return Starlette(routes=routes, lifespan=lifespan)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pathway-agent-a2a")
    parser.add_argument("stage", choices=("clinical", "resource"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    port = args.port or (8101 if args.stage == "clinical" else 8102)
    uvicorn.run(
        create_a2a_app(args.stage, host=args.host, port=port), host=args.host, port=port
    )


if __name__ == "__main__":
    main()
