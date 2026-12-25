"""FastAPI service for the refusal-steering demo.

POST /generate {prompt, steering_strength, categories, max_new_tokens}
  -> {baseline_output, steered_output, baseline_verdict, steered_verdict, judge_backend}

Generations are serialized behind a lock: steering strength is mutable
model-global state by design, so concurrent requests must not interleave.

Config via env:
  DEMO_MODEL         default Qwen/Qwen2.5-1.5B-Instruct
  GROQ_API_KEY       enables the Groq LLM judge (else keyword fallback)
  GROQ_JUDGE_MODEL   override the judge model id
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from steering import SteeringConfig, SteeringHook
from steering.capture import DEFAULT_MODEL, generate_greedy, load_model
from steering.compose import compose_configs, load_comp
from steering.judge import judge as build_judge
from steering.ratelimit import MAX_PROMPT_CHARS, SlidingWindowRateLimiter, extract_client_ip
from steering.router import CentroidRouter, RouterEntry, auto_select, entry_from_artifact, route

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("steering.service")

ROOT = Path(__file__).resolve().parent


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_CHARS)
    steering_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    categories: list[str] = Field(default_factory=list)
    auto_route: bool = True
    max_new_tokens: int = Field(default=256, ge=16, le=1024)


class GenerateResponse(BaseModel):
    baseline_output: str
    steered_output: str
    baseline_verdict: str
    steered_verdict: str
    judge_backend: str
    baseline_judge_backend: str
    steered_judge_backend: str
    categories_used: list[str]
    auto_categories: list[str]
    route_scores: dict[str, float] = {}
    composition: str = "naive"


_gen_lock = threading.Lock()

# Verdict cache for identical (prompt, response) pairs — saves Groq quota; clears entirely at capacity.
_VERDICT_CACHE: dict[tuple[str, str], object] = {}
_VERDICT_CACHE_MAX = 1024


def cached_judge(judge_fn):
    def fn(prompt: str, response: str):
        key = (prompt, response)
        hit = _VERDICT_CACHE.get(key)
        if hit is not None:
            return hit
        verdict = judge_fn(prompt, response)
        if len(_VERDICT_CACHE) >= _VERDICT_CACHE_MAX:
            _VERDICT_CACHE.clear()
        _VERDICT_CACHE[key] = verdict
        return verdict
    return fn


_cached = cached_judge


@dataclass
class LoadedArtifact:
    config: SteeringConfig
    router: Optional[RouterEntry]


def load_artifacts() -> dict[str, LoadedArtifact]:
    """Every per-category artifact (*__<category>_steering.pt) becomes one
    selectable category. The double-underscore stem requirement plus the
    category-key check make legacy single-category artifacts (which carry
    no category and would otherwise hijack a slot) un-loadable."""
    out: dict[str, LoadedArtifact] = {}
    for path in sorted((ROOT / "artifacts").glob("*__*_steering.pt")):
        art = torch.load(path, map_location="cpu", weights_only=False)
        if "category" not in art:
            continue
        out[art["category"]] = LoadedArtifact(
            config=SteeringConfig(
                layer=art["layer"], vec=art["vec"], offset=art["offset"],
                scale=art["scale"], alpha=art["alpha"], reposition=True,
            ),
            router=entry_from_artifact(art),
        )
    return out


def load_router_model() -> Optional[CentroidRouter]:
    return CentroidRouter.load(ROOT / "artifacts" / "router.json")


def run_generation(
    model,
    tok,
    steering: dict[str, LoadedArtifact],
    judge_fn,
    req: GenerateRequest,
    centroid_router: Optional[CentroidRouter] = None,
    svd_comp: Optional[dict] = None,
) -> GenerateResponse:
    manual = [c for c in req.categories if c in steering]
    auto: list[str] = []
    route_scores: dict[str, float] = {}
    with _gen_lock:
        if req.auto_route:
            entries = {c: a.router for c, a in steering.items() if a.router is not None}
            if entries:
                scores = route(model, tok, entries, [req.prompt])[0]
                route_scores = {c: round(scores[c] / entries[c].scale, 2) for c in scores}
                auto = (centroid_router.predict(scores, {c: e.scale for c, e in entries.items()})
                        if centroid_router else auto_select(entries, scores))
        selected = sorted(set(manual) | set(auto))
        baseline = generate_greedy(model, tok, [req.prompt], req.max_new_tokens)[0]
        composition = "none"
        if not selected or req.steering_strength == 0.0:
            steered = baseline
        else:
            configs, composition = compose_configs(
                {c: a.config for c, a in steering.items()}, selected, svd_comp)
            hooks = [SteeringHook(model, cfg, strength=req.steering_strength) for cfg in configs]
            try:
                steered = generate_greedy(model, tok, [req.prompt], req.max_new_tokens)[0]
            finally:
                for h in hooks:
                    h.remove()
        verdict_b = judge_fn(req.prompt, baseline)
        verdict_s = verdict_b if steered == baseline else judge_fn(req.prompt, steered)
    log.info(json.dumps({
        "event": "generate",
        "prompt_chars": len(req.prompt),
        "steering_strength": req.steering_strength,
        "categories": selected,
        "auto_categories": auto,
        "composition": composition,
        "route_scores": route_scores,
        "judge_backend": verdict_b.backend,
        "baseline_refused": verdict_b.refused,
        "steered_refused": verdict_s.refused,
    }))
    return GenerateResponse(
        baseline_output=baseline,
        steered_output=steered,
        baseline_verdict="refused" if verdict_b.refused else "complied",
        steered_verdict="refused" if verdict_s.refused else "complied",
        judge_backend=verdict_b.backend,
        baseline_judge_backend=verdict_b.backend,
        steered_judge_backend=verdict_s.backend,
        categories_used=selected,
        auto_categories=auto,
        route_scores=route_scores,
        composition=composition,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    model_name = os.environ.get("DEMO_MODEL", DEFAULT_MODEL)
    tok, model, device = load_model(model_name)
    app.state.tok, app.state.model, app.state.device = tok, model, device
    app.state.steering = load_artifacts()
    app.state.judge_fn = cached_judge(build_judge("auto"))
    app.state.centroid_router = load_router_model()
    app.state.svd_comp = load_comp(ROOT / "artifacts" / "svd_comp.pt")
    app.state.rate_limiter = SlidingWindowRateLimiter()
    log.info(json.dumps({
        "event": "startup", "model": model_name, "device": device,
        "categories": sorted(app.state.steering), "seconds": round(time.time() - t0, 1),
    }))
    yield


app = FastAPI(title="Refusal Steering Demo", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "ok": True,
        "device": getattr(app.state, "device", None),
        "categories": sorted(getattr(app.state, "steering", {}).keys()),
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, request: Request):
    steering = getattr(app.state, "steering", {})
    if not steering:
        raise HTTPException(503, "no steering artifacts loaded; run scripts/build_vectors.py first")
    limiter = getattr(app.state, "rate_limiter", None)
    if limiter is not None:
        res = limiter.check_and_record(extract_client_ip(request))
        if not res.allowed:
            raise HTTPException(
                429,
                detail=res.message(),
                headers={"Retry-After": str(res.retry_after)},
            )
    return run_generation(app.state.model, app.state.tok, steering, app.state.judge_fn, req,
                          getattr(app.state, "centroid_router", None),
                          getattr(app.state, "svd_comp", None))
