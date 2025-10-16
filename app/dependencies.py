from __future__ import annotations

from fastapi import HTTPException, Request, status

from app.services.orchestrator import MultiAgentOrchestrator


def get_orchestrator(request: Request) -> MultiAgentOrchestrator:
    orchestrator: MultiAgentOrchestrator | None = getattr(request.app.state, "orchestrator", None)
    if orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Orchestrator is not ready. Check startup logs for errors.",
        )
    return orchestrator
