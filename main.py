"""
Synapse AI Bharat — Production-Ready FastAPI Backend (main.py)

Modules included:
1. Security Hardening: Security headers (HSTS, CSP, X-Frame-Options, X-Content-Type-Options,
   Referrer-Policy), sliding-window rate limiter, request-ID tracing, audit log, bcrypt hashing.
2. RS256 JWT Auth & RBAC: 7 roles (SUPER_ADMIN, ADMIN, DISTRIBUTOR, MENTOR, CREATOR, STUDENT, USER)
   with permission-based FastAPI dependency injection.
3. Multi-Provider AI Gateway: Async router supporting Gemini, OpenAI, Hugging Face, and
   YouTube Data API v3 with automatic fallback chaining and timeouts.
4. SHA-256 Hash-Chained Commission Ledger: Append-only, tamper-evident ledger with automated
   role-based split calculations (DISTRIBUTOR, MENTOR, CREATOR, PLATFORM) and chain verification.
5. DPDP Act 2023 Compliance: Consent grant/withdrawal, Right to Access export, Right to Erasure,
   PII masking, and grievance redressal endpoints.
6. Frontend Optimization: GZip compression, ETag / 304 Not Modified, Cache-Control, cursor
   pagination, and lightweight /bootstrap endpoint.
7. AST-Safe Math Mentor: Socratic step-by-step math mentoring with safe AST evaluation (no eval()).
8. Live Camera & Filter Metadata Service: WebSocket (/ws/camera/{session_id}) and REST fallback
   (/camera/process-frame-meta) for real-time AR filter metadata.

Quick Start / Run Instructions:
1. Install dependencies:
   pip install fastapi uvicorn httpx pydantic pyjwt cryptography passlib[bcrypt]

2. (Optional) Set environment variables:
   export GEMINI_API_KEY="your-gemini-key"
   export OPENAI_API_KEY="your-openai-key"
   export HF_API_KEY="your-huggingface-key"
   export YOUTUBE_API_KEY="your-youtube-key"

3. Run in development:
   uvicorn main:app --host 0.0.0.0 --${PORT:-8000}--reload

4. Run in production:
   uvicorn main:app --host 0.0.0.0 --${port 8000} --workers 4

5. Open interactive API docs:
   http://localhost:8000/docs
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import operator
import os
import re
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Deque, Dict, List, Optional

import httpx
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, Field

# ---------------------------------------------------------------------------
# Logging & App Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("synapse_ai_bharat")

APP_NAME = "Synapse AI Bharat API"
APP_VERSION = "1.0.0"
DATA_REGION = os.getenv("DATA_REGION", "ap-south-1")
GRIEVANCE_EMAIL = os.getenv("GRIEVANCE_OFFICER_EMAIL", "grievance@synapseaibharat.example")
CORS_ORIGINS = ["synaps-ai-bharat-production.up.railway.app"]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HF_API_KEY = os.getenv("HF_API_KEY", "")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer_scheme = HTTPBearer(auto_error=False)

# ---------------------------------------------------------------------------
# RS256 Key Generation (Use persistent PEM files/Secrets Manager in production)
# ---------------------------------------------------------------------------
def _load_or_generate_rsa_keys() -> tuple[bytes, bytes]:
    priv_env = os.getenv("JWT_PRIVATE_KEY_PEM")
    pub_env = os.getenv("JWT_PUBLIC_KEY_PEM")
    if priv_env and pub_env:
        return priv_env.encode(), pub_env.encode()
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


JWT_PRIVATE_KEY, JWT_PUBLIC_KEY = _load_or_generate_rsa_keys()
JWT_ALGORITHM = "RS256"
ACCESS_TOKEN_MINUTES = 30
REFRESH_TOKEN_DAYS = 14

# ---------------------------------------------------------------------------
# FastAPI App & Middleware
# ---------------------------------------------------------------------------
app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "Synapse AI Bharat unified backend featuring RS256 JWT RBAC, multi-provider "
        "AI gateway, SHA-256 commission ledger, DPDP Act 2023 compliance, frontend "
        "optimizations, AST-safe math mentoring, and live camera filter metadata."
    ),
)

app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sliding-window in-memory rate limiter (use Redis in multi-worker production)
RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "120"))
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60"))
_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


@app.middleware("http")
async def security_and_tracing_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    client_ip = request.client.host if request.client else "unknown"

    # Sliding-window rate limit
    now = time.monotonic()
    bucket = _rate_buckets[client_ip]
    while bucket and (now - bucket[0]) > RATE_LIMIT_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_MAX:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Rate limit exceeded. Please try again later."},
            headers={"X-Request-ID": request_id},
        )
    bucket.append(now)

    start = time.perf_counter()
    response: Response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Security Hardening Headers
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains; preload"
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(self), geolocation=()"

    logger.info(
        "req_id=%s ip=%s method=%s path=%s status=%d duration_ms=%.2f",
        request_id,
        client_ip,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


# ---------------------------------------------------------------------------
# Roles & RBAC Permissions
# ---------------------------------------------------------------------------
class Role(str, Enum):
    SUPER_ADMIN = "SUPER_ADMIN"
    ADMIN = "ADMIN"
    DISTRIBUTOR = "DISTRIBUTOR"
    MENTOR = "MENTOR"
    CREATOR = "CREATOR"
    STUDENT = "STUDENT"
    USER = "USER"


ROLE_PERMISSIONS: Dict[Role, set[str]] = {
    Role.SUPER_ADMIN: {"*"},
    Role.ADMIN: {
        "ai:chat",
        "ledger:read",
        "ledger:write",
        "dpdp:admin",
        "math:mentor",
        "camera:use",
        "users:read",
    },
    Role.DISTRIBUTOR: {"ai:chat", "ledger:read", "ledger:write", "camera:use"},
    Role.MENTOR: {"ai:chat", "ledger:read", "math:mentor", "camera:use"},
    Role.CREATOR: {"ai:chat", "ledger:read", "camera:use"},
    Role.STUDENT: {"ai:chat", "math:mentor", "camera:use"},
    Role.USER: {"ai:chat", "camera:use"},
}


# ---------------------------------------------------------------------------
# In-Memory Stores (Replace with PostgreSQL + Redis in production)
# ---------------------------------------------------------------------------
USERS_DB: Dict[str, Dict[str, Any]] = {}
CONSENTS_DB: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
GRIEVANCES_DB: List[Dict[str, Any]] = []
AUDIT_LOGS: List[Dict[str, Any]] = []
FEED_ITEMS: List[Dict[str, Any]] = [
    {"id": f"item_{i:03d}", "title": f"Synapse Update #{i}", "category": "ai"}
    for i in range(1, 26)
]


class LedgerEntry(BaseModel):
    index: int
    timestamp: str
    transaction_id: str
    gross_amount: float
    splits: Dict[str, float]
    beneficiary_id: str
    previous_hash: str
    entry_hash: str


LEDGER_CHAIN: List[LedgerEntry] = []


def _compute_entry_hash(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------------------
# Auth & Helper Functions
# ---------------------------------------------------------------------------
def _mask_pii(value: str) -> str:
    if "@" in value:
        local, domain = value.split("@", 1)
        masked = local[:2] + "***" if len(local) > 2 else "***"
        return f"{masked}@{domain}"
    if len(value) > 4:
        return value[:2] + "*" * (len(value) - 4) + value[-2:]
    return "****"


def create_token(user_id: str, role: Role, token_type: str = "access") -> str:
    now = datetime.now(timezone.utc)
    exp = now + (
        timedelta(minutes=ACCESS_TOKEN_MINUTES)
        if token_type == "access"
        else timedelta(days=REFRESH_TOKEN_DAYS)
    )
    payload = {
        "sub": user_id,
        "role": role.value,
        "type": token_type,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, JWT_PRIVATE_KEY, algorithm=JWT_ALGORITHM)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Dict[str, Any]:
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header",
        )
    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_PUBLIC_KEY,
            algorithms=[JWT_ALGORITHM],
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {exc}",
        ) from exc

    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token type",
        )
    user = USERS_DB.get(payload.get("sub", ""))
    if not user or user.get("erased"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or erased",
        )
    return user


def require_permissions(*required: str):
    def _checker(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        role = Role(user["role"])
        perms = ROLE_PERMISSIONS.get(role, set())
        if "*" in perms or all(p in perms for p in required):
            return user
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Missing required permissions: {', '.join(required)}",
        )

    return _checker


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=100)
    role: Role = Role.USER


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = ACCESS_TOKEN_MINUTES * 60


class AIRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    provider_order: List[str] = Field(
        default_factory=lambda: ["gemini", "openai", "huggingface", "youtube"]
    )


class CommissionRequest(BaseModel):
    transaction_id: str = Field(..., min_length=3, max_length=64)
    gross_amount: float = Field(..., gt=0)
    beneficiary_id: str = Field(..., min_length=1, max_length=64)


class ConsentRequest(BaseModel):
    purpose: str = Field(..., examples=["ai_chat", "camera_media", "analytics", "payouts"])
    granted: bool
    consent_version: str = "2023.1"


class GrievanceRequest(BaseModel):
    subject: str = Field(..., min_length=3, max_length=150)
    description: str = Field(..., min_length=10, max_length=2000)


class MathMentorRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=200)
    student_attempt: Optional[float] = None
    hint_level: int = Field(default=1, ge=1, le=3)


class CameraFrameMeta(BaseModel):
    session_id: str = Field(..., min_length=2, max_length=64)
    filter_preset: str = Field(default="natural", examples=["natural", "vivid", "noir", "warm", "cinematic", "hdr"])
    bokeh_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    beauty_level: float = Field(default=0.0, ge=0.0, le=1.0)
    exposure_ev: float = Field(default=0.0, ge=-2.0, le=2.0)
    face_landmarks_count: int = Field(default=0, ge=0, le=478)
    fps: float = Field(default=30.0, ge=1.0, le=120.0)


# ---------------------------------------------------------------------------
# Health & Frontend Optimization (/bootstrap, ETag, Cursor Pagination)
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
        "region": DATA_REGION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/bootstrap", tags=["Frontend Optimization"])
async def bootstrap(request: Request, response: Response):
    payload = {
        "app": APP_NAME,
        "version": APP_VERSION,
        "region": DATA_REGION,
        "roles": [r.value for r in Role],
        "camera_filters": ["natural", "vivid", "noir", "warm", "cool", "cinematic", "hdr", "sepia"],
        "ai_providers": ["gemini", "openai", "huggingface", "youtube"],
        "dpdp_version": "2023.1",
    }
    etag = '"' + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16] + '"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
    response.headers["ETag"] = etag
    response.headers["Cache-Control"] = "public, max-age=60"
    return payload


@app.get("/feed", tags=["Frontend Optimization"])
async def get_feed(
    cursor: Optional[str] = Query(default=None),
    limit: int = Query(default=10, ge=1, le=50),
):
    start_idx = 0
    if cursor:
        for i, item in enumerate(FEED_ITEMS):
            if item["id"] == cursor:
                start_idx = i + 1
                break
    sliced = FEED_ITEMS[start_idx : start_idx + limit]
    next_cursor = sliced[-1]["id"] if (start_idx + limit) < len(FEED_ITEMS) and sliced else None
    return {"items": sliced, "next_cursor": next_cursor, "count": len(sliced)}


# ---------------------------------------------------------------------------
# Auth Endpoints
# ---------------------------------------------------------------------------
@app.post("/auth/register", status_code=status.HTTP_201_CREATED, tags=["Auth"])
async def register(body: RegisterRequest):
    email_lower = body.email.lower()
    if any(u["email"] == email_lower for u in USERS_DB.values()):
        raise HTTPException(status_code=409, detail="Email already registered")
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    USERS_DB[user_id] = {
        "user_id": user_id,
        "email": email_lower,
        "full_name": body.full_name,
        "role": body.role.value,
        "password_hash": pwd_context.hash(body.password),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "erased": False,
    }
    return {
        "user_id": user_id,
        "email": _mask_pii(email_lower),
        "role": body.role.value,
    }


@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
async def login(body: LoginRequest):
    email_lower = body.email.lower()
    user = next((u for u in USERS_DB.values() if u["email"] == email_lower and not u.get("erased")), None)
    if not user or not pwd_context.verify(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    role = Role(user["role"])
    return TokenResponse(
        access_token=create_token(user["user_id"], role, "access"),
        refresh_token=create_token(user["user_id"], role, "refresh"),
    )


# ---------------------------------------------------------------------------
# Multi-Provider AI Gateway (Gemini -> OpenAI -> Hugging Face -> YouTube)
# ---------------------------------------------------------------------------
async def _call_gemini(client: httpx.AsyncClient, prompt: str) -> Optional[str]:
    if not GEMINI_API_KEY:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    resp = await client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


async def _call_openai(client: httpx.AsyncClient, prompt: str) -> Optional[str]:
    if not OPENAI_API_KEY:
        return None
    resp = await client.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": prompt}]},
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


async def _call_huggingface(client: httpx.AsyncClient, prompt: str) -> Optional[str]:
    if not HF_API_KEY:
        return None
    resp = await client.post(
        "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3",
        headers={"Authorization": f"Bearer {HF_API_KEY}"},
        json={"inputs": prompt},
    )
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, list) and data:
        return data[0].get("generated_text", "")
    return str(data)


async def _call_youtube(client: httpx.AsyncClient, prompt: str) -> Optional[str]:
    if not YOUTUBE_API_KEY:
        return None
    resp = await client.get(
        "https://www.googleapis.com/youtube/v3/search",
        params={"part": "snippet", "q": prompt, "maxResults": 3, "type": "video", "key": YOUTUBE_API_KEY},
    )
    resp.raise_for_status()
    items = resp.json().get("items", [])
    titles = [f"- {i['snippet']['title']} (https://youtu.be/{i['id']['videoId']})" for i in items]
    return "Relevant YouTube learning videos:\n" + "\n".join(titles) if titles else None


async def _generate_answer(body: AIRequest) -> tuple[str, str, List[str]]:
    """Try each configured provider in order; return (provider, answer, errors)."""
    handlers = {
        "gemini": _call_gemini,
        "openai": _call_openai,
        "huggingface": _call_huggingface,
        "youtube": _call_youtube,
    }
    errors: List[str] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for provider in body.provider_order:
            fn = handlers.get(provider)
            if not fn:
                continue
            try:
                result = await fn(client, body.prompt)
                if result:
                    return provider, result, errors
                errors.append(f"{provider}: API key not configured")
            except Exception as exc:
                errors.append(f"{provider}: {type(exc).__name__}")
    demo = f"[Demo mode — set API keys in env] Received prompt: {body.prompt[:200]}"
    return "demo_fallback", demo, errors


@app.post("/ai/chat", tags=["Multi-Provider AI Gateway"])
async def ai_chat(body: AIRequest, user: Dict[str, Any] = Depends(require_permissions("ai:chat"))):
    provider, answer, errors = await _generate_answer(body)
    return {
        "provider_used": provider,
        "user_id": user["user_id"],
        "response": answer,
        "fallback_errors": errors,
    }


@app.post("/ask", tags=["Multi-Provider AI Gateway"])
async def ask(body: AIRequest):
    """Public endpoint used by the home page."""
    _, answer, _ = await _generate_answer(body)
    return {"response": answer}


# ---------------------------------------------------------------------------
# SHA-256 Hash-Chained Commission Ledger
# ---------------------------------------------------------------------------
@app.post("/ledger/commission", response_model=LedgerEntry, tags=["Commission Ledger"])
async def record_commission(
    body: CommissionRequest,
    user: Dict[str, Any] = Depends(require_permissions("ledger:write")),
):
    splits = {
        "PLATFORM": round(body.gross_amount * 0.20, 2),
        "CREATOR": round(body.gross_amount * 0.50, 2),
        "MENTOR": round(body.gross_amount * 0.20, 2),
        "DISTRIBUTOR": round(body.gross_amount * 0.10, 2),
    }
    prev_hash = LEDGER_CHAIN[-1].entry_hash if LEDGER_CHAIN else "0" * 64
    index = len(LEDGER_CHAIN)
    ts = datetime.now(timezone.utc).isoformat()
    payload = {
        "index": index,
        "timestamp": ts,
        "transaction_id": body.transaction_id,
        "gross_amount": body.gross_amount,
        "splits": splits,
        "beneficiary_id": body.beneficiary_id,
        "previous_hash": prev_hash,
    }
    entry_hash = _compute_entry_hash(payload)
    entry = LedgerEntry(**payload, entry_hash=entry_hash)
    LEDGER_CHAIN.append(entry)
    AUDIT_LOGS.append({"event": "ledger_append", "actor": user["user_id"], "tx": body.transaction_id, "at": ts})
    return entry


@app.get("/ledger/verify", tags=["Commission Ledger"])
async def verify_ledger_chain(user: Dict[str, Any] = Depends(require_permissions("ledger:read"))):
    prev_hash = "0" * 64
    for entry in LEDGER_CHAIN:
        if entry.previous_hash != prev_hash:
            return {"valid": False, "broken_at_index": entry.index}
        payload = entry.model_dump(exclude={"entry_hash"})
        if _compute_entry_hash(payload) != entry.entry_hash:
            return {"valid": False, "tampered_at_index": entry.index}
        prev_hash = entry.entry_hash
    return {"valid": True, "entries_checked": len(LEDGER_CHAIN)}


# ---------------------------------------------------------------------------
# DPDP Act 2023 Compliance Endpoints
# ---------------------------------------------------------------------------
@app.post("/dpdp/consent", tags=["DPDP Act 2023"])
async def update_consent(body: ConsentRequest, user: Dict[str, Any] = Depends(get_current_user)):
    record = {
        "purpose": body.purpose,
        "granted": body.granted,
        "consent_version": body.consent_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    CONSENTS_DB[user["user_id"]].append(record)
    return {"status": "recorded", "consent": record}


@app.get("/dpdp/export", tags=["DPDP Act 2023"])
async def export_user_data(user: Dict[str, Any] = Depends(get_current_user)):
    return {
        "user_id": user["user_id"],
        "email_masked": _mask_pii(user["email"]),
        "full_name": user["full_name"],
        "role": user["role"],
        "created_at": user["created_at"],
        "consents": CONSENTS_DB.get(user["user_id"], []),
        "data_region": DATA_REGION,
    }


@app.delete("/dpdp/erase", tags=["DPDP Act 2023"])
async def erase_user_data(user: Dict[str, Any] = Depends(get_current_user)):
    uid = user["user_id"]
    USERS_DB[uid]["erased"] = True
    USERS_DB[uid]["email"] = f"erased_{uid}@deleted.invalid"
    USERS_DB[uid]["full_name"] = "REDACTED"
    USERS_DB[uid]["password_hash"] = ""
    CONSENTS_DB.pop(uid, None)
    return {"status": "erased", "user_id": uid, "timestamp": datetime.now(timezone.utc).isoformat()}


@app.post("/dpdp/grievance", tags=["DPDP Act 2023"])
async def submit_grievance(body: GrievanceRequest, user: Dict[str, Any] = Depends(get_current_user)):
    ticket = {
        "ticket_id": f"grv_{uuid.uuid4().hex[:8]}",
        "user_id": user["user_id"],
        "subject": body.subject,
        "description": body.description,
        "grievance_officer": GRIEVANCE_EMAIL,
        "status": "received",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    GRIEVANCES_DB.append(ticket)
    return ticket


# ---------------------------------------------------------------------------
# AST-Safe Logic-Driven Math Mentor (No eval())
# ---------------------------------------------------------------------------
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_safe_eval_node(node.operand)))
    raise ValueError("Unsupported or unsafe math expression")


@app.post("/math/mentor", tags=["Math Mentor"])
async def math_mentor(body: MathMentorRequest, user: Dict[str, Any] = Depends(require_permissions("math:mentor"))):
    cleaned = body.expression.replace("^", "**").strip()
    if not re.fullmatch(r"[0-9+-*/().s%]+", cleaned):
        raise HTTPException(status_code=400, detail="Only basic numeric arithmetic is permitted")
    try:
        tree = ast.parse(cleaned, mode="eval")
        exact = _safe_eval_node(tree)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid expression: {exc}") from exc

    hints = [
        "Hint 1: Follow BODMAS/PEMDAS — solve brackets and exponents before multiplication/division.",
        "Hint 2: Group multiplication and division from left to right before addition and subtraction.",
        f"Hint 3: Final verified result is {exact:g}.",
    ]
    is_correct = None
    if body.student_attempt is not None:
        is_correct = abs(body.student_attempt - exact) < 1e-6

    return {
        "expression": body.expression,
        "hint": hints[body.hint_level - 1],
        "is_correct": is_correct,
        "verified_answer": exact if (body.hint_level == 3 or is_correct) else None,
    }


# ---------------------------------------------------------------------------
# Live Camera & Filter Metadata Service (REST + WebSocket)
# ---------------------------------------------------------------------------
def _process_filter_metadata(meta: CameraFrameMeta) -> Dict[str, Any]:
    return {
        "session_id": meta.session_id,
        "recommended_lut": f"lut_{meta.filter_preset}.cube",
        "bokeh_radius_px": round(meta.bokeh_intensity * 18.0, 1),
        "skin_smooth_strength": round(meta.beauty_level * 0.85, 2),
        "exposure_gain": round(2.0 ** meta.exposure_ev, 3),
        "face_tracking_active": meta.face_landmarks_count > 0,
        "target_fps": min(60.0, max(15.0, meta.fps)),
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/camera/process-frame-meta", tags=["Camera Service"])
async def camera_frame_meta_rest(
    meta: CameraFrameMeta,
    user: Dict[str, Any] = Depends(require_permissions("camera:use")),
):
    return _process_filter_metadata(meta)


@app.websocket("/ws/camera/{session_id}")
async def camera_frame_meta_ws(websocket: WebSocket, session_id: str):
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_json()
            raw["session_id"] = session_id
            meta = CameraFrameMeta(**raw)
            await websocket.send_json(_process_filter_metadata(meta))
    except WebSocketDisconnect:
        logger.info("camera_ws_disconnected session_id=%s", session_id)
    except Exception as exc:
        logger.warning("camera_ws_error session_id=%s err=%s", session_id, exc)
        await websocket.close(code=1003)
with open("index.html") as f:
   html_content = f.read()
@app.get("/app.js", include_in_schema=False)
async def app_js():
    return FileResponse("app.js", media_type="text/javascript")


@app.get("/")
async def get():
    return HTMLResponse(content=html_content)
   
