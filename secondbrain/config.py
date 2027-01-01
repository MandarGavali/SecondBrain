"""Feature flags and thresholds.

Values are read from the environment on EVERY access, so tests and the evaluation
harness can switch configurations at runtime (os.environ[...] = ...). The defaults for k, theta_t, tau,
theta_1, theta_2 and the confidence weights are the starting values in the SRS (section 3.4.6) and the IEEE paper
(Table III). epsilon started at 0.10 there and was calibrated to 0.15 (eval/thresholds.py, docs/TRACEABILITY.md).
"""
import os

# attribute -> (ENV_NAME, type, default)
_DEFS = {
    # models and stores (swapping them needs configuration only, SRS 6.4.3)
    "llm_model": ("LLM_MODEL", str, "gemini-2.5-flash"),
    "llm_fallback_model": ("LLM_FALLBACK_MODEL", str, "gemini-3.5-flash-lite"),  # "none" disables it
    "llm_thinking_budget": ("LLM_THINKING_BUDGET", int, 0),  # 0 = no hidden reasoning, needed for < 3 s
    "llm_timeout_s": ("LLM_TIMEOUT_S", float, 30.0),
    "llm_retry_backoff_s": ("LLM_RETRY_BACKOFF_S", float, 1.0),
    "embedding_model": ("EMBEDDING_MODEL", str, "models/gemini-embedding-2"),
    "embedding_dim": ("EMBEDDING_DIM", int, 768),
    "documents_collection": ("DOCUMENTS_COLLECTION", str, "documents"),
    "memories_collection": ("MEMORIES_COLLECTION", str, "memories"),
    "mongo_db": ("MONGO_DB", str, "secondbrain"),
    # orchestration
    "graph_mode": ("GRAPH_MODE", str, "adaptive"),
    "force_route": ("FORCE_ROUTE", str, ""),
    "enable_router": ("ENABLE_ROUTER", bool, True),
    "router_mode": ("ROUTER_MODE", str, "hybrid"),  # hybrid | heuristic | llm | encoder
    "router_epsilon": ("ROUTER_EPSILON", float, 0.15),  # epsilon: tolerated risk of under-routing
    "simple_k": ("SIMPLE_K", int, 4),
    "retry_k": ("RETRY_K", int, 6),
    "max_agent_steps": ("MAX_AGENT_STEPS", int, 4),
    "max_query_chars": ("MAX_QUERY_CHARS", int, 1000),
    "history_messages": ("HISTORY_MESSAGES", int, 6),
    "enable_memory": ("ENABLE_MEMORY", bool, True),  # 0 -> no long-term recall (Naive RAG baseline)
    "step_min_sim": ("STEP_MIN_SIM", float, 0.65),  # an agent search below this counts as weak evidence
    # LO-MCP
    "enable_lomcp": ("ENABLE_LOMCP", bool, True),
    "lomcp_top_k": ("LOMCP_TOP_K", int, 3),  # k
    "lomcp_margin": ("LOMCP_MARGIN", float, 0.05),  # delta
    "lomcp_min_sim": ("LOMCP_MIN_SIM", float, 0.35),  # theta_t
    "lomcp_always_include": ("LOMCP_ALWAYS_INCLUDE", str, "search_documents"),
    # verification
    "enable_verify": ("ENABLE_VERIFY", bool, True),
    "grade_mode": ("GRADE_MODE", str, "combined"),  # combined (with the groundedness check) | separate
    "w_retrieval": ("CONF_W_RETRIEVAL", float, 0.40),  # w1
    "w_relevance": ("CONF_W_RELEVANCE", float, 0.30),  # w2
    "w_grounded": ("CONF_W_GROUNDED", float, 0.30),  # w3
    "score_rel_min": ("CONF_SCORE_REL_MIN", float, 0.50),  # used for r only when the LLM grader is unavailable
    "conf_accept": ("CONF_ACCEPT", float, 0.60),  # theta_2
    "conf_high": ("CONF_HIGH", float, 0.80),
    "max_retries": ("MAX_RETRIES", int, 1),
    "review_contact": ("REVIEW_CONTACT", str, "the document administrator"),
    # ingestion
    "upload_mode": ("UPLOAD_MODE", str, "auto"),  # auto (queue if a worker is running) | queue | inline
    "upload_max_mb": ("UPLOAD_MAX_MB", int, 20),
    "upload_max_pages": ("UPLOAD_MAX_PAGES", int, 300),
    "replace_same_name": ("REPLACE_SAME_NAME", bool, True),  # a new version deprecates the old one
    "mcp_upload_dir": ("MCP_UPLOAD_DIR", str, ""),  # folder MCP uploads must be in (default: home folder)
    "chunk_mode": ("CHUNK_MODE", str, "semantic"),  # semantic | fixed
    "chunk_size": ("CHUNK_SIZE", int, 1000),
    "chunk_overlap": ("CHUNK_OVERLAP", int, 200),
    "quality_enabled": ("QUALITY_ENABLED", bool, True),
    "quality_min_score": ("QUALITY_MIN_SCORE", float, 0.50),  # theta_1
    "quality_alpha": ("QUALITY_ALPHA", float, 0.70),  # alpha: weight of the cross-encoder in Q(c)
    "quality_min_text": ("QUALITY_MIN_TEXT", float, 0.60),  # smallest share of ordinary text
    "cross_encoder": ("CROSS_ENCODER", bool, True),
    "quality_min_chars": ("QUALITY_MIN_CHARS", int, 60),
    "quality_min_alpha": ("QUALITY_MIN_ALPHA", float, 0.55),
    # AAM
    "enable_aam": ("ENABLE_AAM", bool, True),
    "aam_mode": ("AAM_MODE", str, "queue"),  # queue (falls back to background without a worker) | background | inline
    "aam_sim_threshold": ("AAM_SIM_THRESHOLD", float, 0.80),  # tau
    "aam_max_facts": ("AAM_MAX_FACTS", int, 8),
    "memory_decay": ("MEMORY_DECAY", float, 0.0),  # lambda per day; only for the age-decay baseline
}


class _Settings:
    def __getattr__(self, name):
        try:
            env, typ, default = _DEFS[name]
        except KeyError:
            raise AttributeError(name) from None
        raw = os.getenv(env)
        if raw is None or raw.strip() == "":
            return default
        raw = raw.strip()
        if typ is bool:
            return raw.lower() in {"1", "true", "yes", "on"}
        try:
            return typ(raw)
        except ValueError:
            return default


settings = _Settings()
