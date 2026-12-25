"""
Application configuration for the AI Sales Lead Bot.

Centralises all environment variable loading via ``pydantic-settings`` and
provides a factory function (``get_llm``) that returns the correct LangChain
chat model based on the ``LLM_PROVIDER`` env var.

Supported providers:
- **anthropic** — Claude via ``langchain-anthropic``
- **openai** — GPT-4o via ``langchain-openai``
- **groq** — Llama via ``langchain-groq``
- **xai** — Grok via OpenAI-compatible endpoint

Usage::

    from app.config import settings, get_llm

    llm = get_llm()                   # Returns configured ChatModel
    print(settings.sf_instance_url)   # Salesforce instance URL
"""

from __future__ import annotations

import logging
from enum import Enum
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.logging_ctx import JsonLogFormatter, PiiMaskingFormatter, RequestContextFilter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class LLMProvider(str, Enum):
    """Supported LLM providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GROQ = "groq"
    XAI = "xai"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """
    Application settings loaded from environment variables and ``.env`` file.

    All secrets use ``SecretStr`` so they never appear in logs, repr, or
    serialisation output.  Access the raw value via ``.get_secret_value()``.
    """

    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM configuration ------------------------------------------------

    llm_provider: LLMProvider = Field(
        default=LLMProvider.XAI,
        description="Which LLM backend to use: anthropic | openai | groq | xai",
    )
    llm_model: str | None = Field(
        default=None,
        description=(
            "Override the default model for the chosen provider. "
            "If not set, a sensible default is selected per provider."
        ),
    )
    llm_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for the LLM.",
    )
    llm_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        description="Per-call timeout (seconds) for LLM requests. Kills hung calls.",
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        description="Bounded retries on transient LLM errors (provider SDK handles backoff).",
    )
    llm_structured_output: bool = Field(
        default=False,
        description=(
            "Use the provider's native with_structured_output for extraction/"
            "routing. Off by default; falls back to JSON parsing on any error. "
            "Verify the active provider supports it before enabling."
        ),
    )

    # Provider API keys (only the active provider's key is required)
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    xai_api_key: SecretStr | None = None

    # --- Salesforce --------------------------------------------------------

    sf_instance_url: str = Field(
        default="https://login.salesforce.com",
        description="Salesforce instance URL",
    )
    sf_client_id: SecretStr | None = Field(
        default=None, description="Connected App consumer key"
    )
    sf_client_secret: SecretStr | None = Field(
        default=None, description="Connected App consumer secret"
    )
    sf_username: str | None = Field(
        default=None, description="Salesforce integration user"
    )
    sf_password: SecretStr | None = Field(
        default=None, description="Salesforce password"
    )
    sf_security_token: SecretStr | None = Field(
        default=None, description="Salesforce security token"
    )
    sf_request_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Timeout (seconds) for each Salesforce HTTP call: the token calls and the data calls.",
    )

    # --- Persistence -------------------------------------------------------

    database_url: SecretStr | None = Field(
        default=None,
        description=(
            "Postgres connection string for the durable LangGraph checkpointer "
            "(use Neon's direct / non-pooled endpoint). When unset, an in-memory "
            "MemorySaver is used — fine for local dev and the test suite."
        ),
    )

    # --- Server / deployment -----------------------------------------------

    backend_url: str = Field(
        default="http://localhost:8000",
        description="Public backend URL (used by frontend widget)",
    )
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173",
        description="Allowed CORS origins (comma-separated string)",
    )
    log_level: str = Field(
        default="INFO",
        description="Python logging level",
    )
    log_format: str = Field(
        default="text",
        description=(
            "Log output format: 'text' (human-readable) or 'json' (structured, "
            "one object per line — for Azure Log Analytics)."
        ),
    )
    langchain_tracing_v2: bool = Field(
        default=False,
        description=(
            "Legacy LangSmith on-switch (env LANGCHAIN_TRACING_V2). Prefer "
            "langsmith_tracing; any of the four flags enables tracing (see tracing_enabled)."
        ),
    )
    langsmith_tracing: bool = Field(
        default=False,
        description=(
            "Canonical LangSmith on-switch (env LANGSMITH_TRACING). When on, an "
            "email-masking LangChainTracer is attached to every graph run."
        ),
    )
    langsmith_tracing_v2: bool = Field(
        default=False,
        description=(
            "LangSmith on-switch (env LANGSMITH_TRACING_V2), also read by LangSmith. "
            "Prefer langsmith_tracing; any of the four flags enables tracing (see tracing_enabled)."
        ),
    )
    langchain_tracing: bool = Field(
        default=False,
        description=(
            "Legacy LangSmith on-switch (env LANGCHAIN_TRACING), also read by LangSmith. "
            "Prefer langsmith_tracing; any of the four flags enables tracing (see tracing_enabled)."
        ),
    )
    langsmith_api_key: SecretStr | None = Field(
        default=None,
        description="LangSmith API key (env LANGSMITH_API_KEY). Required to upload traces.",
    )
    langsmith_project: str | None = Field(
        default=None,
        description="LangSmith project name (env LANGSMITH_PROJECT). Defaults to LangSmith's default.",
    )
    app_version: str = Field(
        default="0.1.0",
        description="Application version string",
    )

    # --- Abuse protection --------------------------------------------------

    rate_limit: str = Field(
        default="20/minute",
        description=(
            "Per-IP rate limit for the chat endpoints, in slowapi syntax "
            "(e.g. '20/minute'). Keyed off the real client IP."
        ),
    )
    max_thread_messages: int = Field(
        default=60,
        ge=2,
        description=(
            "Total messages allowed on one thread before the graph "
            "short-circuits to a polite close with no further LLM calls."
        ),
    )

    # --- Site index (TARS answers questions about the portfolio articles) --

    site_index_url: str = Field(
        default="https://www.markandrewmarquez.com/site-index.json",
        description=(
            "The portfolio site's site-index.json (contract v1), loaded in the "
            "background at startup and every site_index_refresh_seconds (a failed "
            "load is retried after 60 s). An https URL, or empty to turn retrieval off."
        ),
    )
    site_index_refresh_seconds: int = Field(
        default=3600,
        ge=60,
        description="Seconds between site-index reloads.",
    )
    site_search_min_score: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum normalised BM25 score (0-1) for the best site chunk to count "
            "as a match."
        ),
    )

    @field_validator("site_index_url")
    @classmethod
    def _site_index_url_is_https_or_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        parts = urlsplit(value)
        if parts.scheme != "https" or not parts.netloc:
            raise ValueError("must be an https:// URL, or empty to turn retrieval off")
        return value

    # --- Computed helpers --------------------------------------------------

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse the comma-separated ``cors_origins`` string into a list."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def tracing_enabled(self) -> bool:
        """True if any of the four env names LangSmith turns tracing on from is set."""
        # We attach the masked tracer whenever any of our flags is on: a run then
        # traces masked or fails closed in langchain_core, never unmasked.
        return (
            self.langsmith_tracing
            or self.langchain_tracing_v2
            or self.langsmith_tracing_v2
            or self.langchain_tracing
        )

    # --- Convenience -------------------------------------------------------

    @property
    def active_api_key(self) -> SecretStr:
        """Return the API key for the currently configured provider."""
        key_map: dict[LLMProvider, SecretStr | None] = {
            LLMProvider.ANTHROPIC: self.anthropic_api_key,
            LLMProvider.OPENAI: self.openai_api_key,
            LLMProvider.GROQ: self.groq_api_key,
            LLMProvider.XAI: self.xai_api_key,
        }
        key = key_map.get(self.llm_provider)
        if key is None:
            raise ValueError(
                f"No API key configured for provider '{self.llm_provider.value}'. "
                f"Set the {self.llm_provider.value.upper()}_API_KEY environment variable."
            )
        return key

    @property
    def salesforce_configured(self) -> bool:
        """True if minimum Salesforce credentials are present."""
        return bool(
            self.sf_client_id
            and self.sf_client_secret
            and self.sf_username
            and self.sf_password
        )


# ---------------------------------------------------------------------------
# Singleton settings instance
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached application settings instance.

    Uses ``lru_cache`` so the ``.env`` file is only read once.
    """
    return Settings()


# Convenience alias — importable as ``from app.config import settings``
settings = get_settings()


# ---------------------------------------------------------------------------
# Default model names per provider
# ---------------------------------------------------------------------------

# Checked 2026-10-17 against each provider's models docs. Every builder sends
# ``temperature``, so a default must accept it: Claude 4.7+ return 400 on a
# non-default temperature and GPT-6 reasoning models need it removed, which rules
# out the Claude 5 and GPT-6 lines until the builders change.
_DEFAULT_MODELS: dict[LLMProvider, str] = {
    LLMProvider.ANTHROPIC: "claude-sonnet-4-6",  # platform.claude.com/docs/en/about-claude/model-deprecations
    LLMProvider.OPENAI: "gpt-4o",  # developers.openai.com/api/docs/deprecations (shuts down 2027-01-14)
    LLMProvider.GROQ: "llama-3.3-70b-versatile",  # console.groq.com/docs/models (Production)
    LLMProvider.XAI: "grok-4.3",  # docs.x.ai/docs/models; also prod's LLM_MODEL
}


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def get_llm(
    provider: LLMProvider | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> Any:
    """
    Instantiate and return a LangChain chat model for the configured provider.

    Parameters
    ----------
    provider : LLMProvider | None
        Override the provider from settings.  Defaults to
        ``settings.llm_provider``.
    model : str | None
        Override the model name.  Defaults to ``settings.llm_model`` or
        the provider's default.
    temperature : float | None
        Override the sampling temperature.  Defaults to
        ``settings.llm_temperature``.

    Returns
    -------
    BaseChatModel
        A LangChain chat model instance ready for ``.ainvoke()``.

    Raises
    ------
    ValueError
        If the provider is unrecognised or the required API key is missing.
    ImportError
        If the provider's LangChain integration package is not installed.
    """
    _settings = get_settings()
    provider = provider or _settings.llm_provider
    model = model or _settings.llm_model or _DEFAULT_MODELS[provider]
    temperature = temperature if temperature is not None else _settings.llm_temperature

    logger.info(
        "Initialising LLM: provider=%s  model=%s  temperature=%.2f",
        provider.value,
        model,
        temperature,
    )

    if provider == LLMProvider.ANTHROPIC:
        return _build_anthropic(model, temperature, _settings)

    if provider == LLMProvider.OPENAI:
        return _build_openai(model, temperature, _settings)

    if provider == LLMProvider.GROQ:
        return _build_groq(model, temperature, _settings)

    if provider == LLMProvider.XAI:
        return _build_xai(model, temperature, _settings)

    raise ValueError(f"Unsupported LLM provider: {provider}")


# ---------------------------------------------------------------------------
# Provider-specific builders
# ---------------------------------------------------------------------------

def _build_anthropic(model: str, temperature: float, s: Settings) -> Any:
    """Build a ChatAnthropic instance."""
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:
        raise ImportError(
            "langchain-anthropic is required for the Anthropic provider. "
            "Install it with: pip install langchain-anthropic"
        ) from exc

    if s.anthropic_api_key is None:
        raise ValueError("ANTHROPIC_API_KEY environment variable is not set.")

    return ChatAnthropic(
        model=model,
        temperature=temperature,
        anthropic_api_key=s.anthropic_api_key.get_secret_value(),
        max_tokens=1024,
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
    )


def _build_openai(model: str, temperature: float, s: Settings) -> Any:
    """Build a ChatOpenAI instance."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError(
            "langchain-openai is required for the OpenAI provider. "
            "Install it with: pip install langchain-openai"
        ) from exc

    if s.openai_api_key is None:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=s.openai_api_key.get_secret_value(),
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
        stream_usage=True,  # surface usage_metadata on streamed (astream_events) calls
    )


def _build_groq(model: str, temperature: float, s: Settings) -> Any:
    """Build a ChatGroq instance."""
    try:
        from langchain_groq import ChatGroq
    except ImportError as exc:
        raise ImportError(
            "langchain-groq is required for the Groq provider. "
            "Install it with: pip install langchain-groq"
        ) from exc

    if s.groq_api_key is None:
        raise ValueError("GROQ_API_KEY environment variable is not set.")

    return ChatGroq(
        model=model,
        temperature=temperature,
        groq_api_key=s.groq_api_key.get_secret_value(),
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
    )


def _build_xai(model: str, temperature: float, s: Settings) -> Any:
    """
    Build a chat model for xAI (Grok).

    xAI exposes an OpenAI-compatible API, so we use ``ChatOpenAI`` with
    a custom ``base_url`` pointing to the xAI endpoint.
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError(
            "langchain-openai is required for the xAI provider (OpenAI-compatible). "
            "Install it with: pip install langchain-openai"
        ) from exc

    if s.xai_api_key is None:
        raise ValueError("XAI_API_KEY environment variable is not set.")

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=s.xai_api_key.get_secret_value(),
        base_url="https://api.x.ai/v1",
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
        stream_usage=True,  # surface usage_metadata on streamed (astream_events) calls
    )


# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

def _build_formatter(log_format: str) -> logging.Formatter:
    """
    Return the JSON formatter when ``log_format == 'json'``, else the text one.

    Both mask emails, phone numbers and a SOQL query string in a record's
    traceback.
    """
    if log_format.lower() == "json":
        return JsonLogFormatter()
    return PiiMaskingFormatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | "
        "req=%(request_id)s thread=%(thread_id)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def configure_logging() -> None:
    """
    Set up structured logging for the application.

    Call once at startup from ``server.py``.
    """
    settings = get_settings()
    log_level = settings.log_level.upper()
    level = getattr(logging, log_level, logging.INFO)

    # One handler that injects request_id/thread_id (via the context filter) and
    # formats every line with them. force=True replaces any handler a prior
    # configure_logging() / uvicorn left behind, so the config is deterministic.
    handler = logging.StreamHandler()
    handler.addFilter(RequestContextFilter())
    handler.setFormatter(_build_formatter(settings.log_format))
    logging.basicConfig(level=level, handlers=[handler], force=True)

    # Quieten noisy third-party loggers
    # (httpx2/httpcore2 are the anthropic SDK's HTTP client.)
    for noisy in ("httpx", "httpcore", "httpx2", "httpcore2", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # openai, anthropic and groq are the provider SDKs. At LOG_LEVEL=DEBUG they
    # are held at INFO, which drops each one's DEBUG request dump (its
    # ``_base_client`` logger writes the whole request, so the prompt and the
    # visitor's messages). At INFO they keep the "Retrying request to <path> in
    # N seconds" line, which holds only the URL path and the delay. At WARNING
    # and above they follow LOG_LEVEL. An SDK's own switch (OPENAI_LOG,
    # ANTHROPIC_LOG or GROQ_LOG set to debug or info) is read when the SDK is
    # imported, which is after this call, and overrides it: leave those unset.
    for sdk in ("openai", "anthropic", "groq"):
        logging.getLogger(sdk).setLevel(max(level, logging.INFO))

    logger.info("Logging configured at %s level", log_level)
