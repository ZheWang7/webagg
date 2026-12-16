"""Central configuration for webagg-citations (Exp 2-C, citation domain).

Parameter names and defaults follow webaggr.pdf and the implementation
guide's parameter table (Table 4). Values changed for Exp 2-S are noted.
"""
import os
from pathlib import Path


def _load_env_file(path, *, _skip=("RUN_LIVE", "RUN_ONLINE")) -> None:
    """Auto-load KEY=VALUE lines from .env (same convenience as the finance
    webagg repo). Shell values win (setdefault), and the two spend/network
    GATES are never loaded from file — arming spend stays a deliberate,
    per-session shell decision, not a forgotten line in a dotfile."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in _skip:
            os.environ.setdefault(key, value)


# Anchor everything to the package, never the process CWD
# (prompts opened relative to CWD crash mid-run; see methodology notes).
ROOT_DIR = Path(__file__).resolve().parent          # .../webaggs
PROJECT_DIR = ROOT_DIR.parent                       # repo root
PROMPTS_DIR = ROOT_DIR / "prompts"
_load_env_file(PROJECT_DIR / ".env")   # keys from .env; gates shell-only
# Overridable so tests and pilot runs never touch the real experiment data.
DATA_DIR = Path(os.environ.get("WEBAGG_DATA_DIR", str(PROJECT_DIR / "data")))

# --- Stopping rule (webaggr.pdf §3.2-3.3) -------------------------------
EPS_G = 0.05        # per-group unseen-mass target: Exp 2-S live arm runs at 0.05
DELTA_M = 0.05      # stopping deviation budget (anytime-valid)
ETA = 0.20          # frontier-exhaustion threshold on residual yield
BETA = 1.0          # frontier-credit weight in U_hat (eq. 1)
Y_CAP = 12          # per-occasion novelty cap = increment bound (Assumption 1b)
MAX_STEPS = 200     # tau_max: budget cap on capture occasions
SEED_DEPTH = 12     # seed formulations per run (production seeder depth)

# --- Economics (webaggr.pdf App. B) -------------------------------------
LAMBDA_PER_RECORD = 0.50   # $ value of one new record; 0 once all strata certified
SEARCH_COST = 0.02         # $ per search issuance (Serper)
BUDGET_USD = 5.0           # per-entity search budget

# --- Reader / fidelity (webaggr.pdf §7) ---------------------------------
DELTA_E = 0.05      # conformal extraction miscoverage
TOL_REL = 0.02      # checksum relative tolerance (SUM claims)
# eps_F is a per-domain calibrated constant (impl guide §13.4). The NHL
# domain has NO calibrated eps_F yet; reports must say so loudly.
EPS_F_CALIBRATED = None

# --- Source-class reliability priors (webaggr.pdf §4) -------------------
# NHL domain analogue of the regulatory/vendor/news/blog ladder.
CLASS_PRIORS = {
    "stats_vendor": 0.80,   # hockey-reference, espn, quanthockey, hockeydb, ...
    "news": 0.60,           # press / sports media
    "other": 0.40,          # blogs, forums, everything else
    "citation_index": 0.80, # a paginated citation index (OpenAlex, Europe PMC)
}

# Typed bound for the points validator (canon.canonical_points): the NHL
# career record is 2,857 points (Gretzky) and the season record 215, so any
# value above this is a look-alike number, never a real points figure.
POINTS_MAX = 4000

# --- Oracle deny list (PREREGISTRATION_EXP2C.md rev 3) -------------------
# OpenCitations defines truth and is DENIED at run time (withheld-registry
# design, webaggr.pdf §9). OpenAlex and Europe PMC are the agent's two
# paginated enumerators; publisher pages, blogs and the rest of the web
# stay fair game.
DENY_DOMAINS = ("opencitations.net",)

# --- Index pagination plug-in (prereg §6.2; webaggr.pdf Def. 5) -----------
# One index page = one capture occasion. The page size we REQUEST is the
# per-occasion novelty bound by construction, so the experiment runs with
# Y_CAP = INDEX_PAGE_SIZE (Assumption 1b holds as written).
INDEX_PAGE_SIZE = 50
# Intake truncation (impl guide's sanctioned tightening): an occasion may
# credit at most Y_CAP NEW records; the excess stays unseen mass.
TRUNCATE_INTAKE = True
# How an index page is read: "structured" parses the API's own rows
# (no transcription error on DOIs); "llm" sends the rendered page through
# the certified LLM reader + conformal gate (slower; kept as an arm).
INDEX_READER = "structured"
INDEX_PAGE_COST = 0.001    # $ per index-page occasion (API usage, approx.)
INDEX_PAGE_RETRIES = 2     # re-enqueue a failed page this many times
# The record universe is DOI-registered citing works (the oracle's
# universe): rows without a DOI are rejected by the typed validator.
CITE_REQUIRE_DOI = True

# Citation records carry value 1 (f_Q = COUNT via the unchanged SUM path).
CITE_VALUE = 1
# Aggregate claims are DISABLED in this domain (pre-registered): cited-by
# counts differ across indexing universes (Scholar > S2 > OpenAlex), so a
# corroborated-but-wrong COUNT would poison the cardinality brake. Exp 2-C
# tests the STATISTICAL path pure; the checksum path was Exp 2-S's story.
CLAIMS_ENABLED = False

# --- LLM (single-provider design: one API, one model) --------------------
# gpt-5-mini (used by the five first-cohort runs) was retired by OpenAI and
# answers 404 since December 2026. Its successor in the same tier is pinned
# to a dated snapshot so every run of the extension uses the same model.
LLM_MODEL = os.environ.get("WEBAGG_LLM_MODEL", "gpt-5.4-mini-2026-03-17")
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
SERPER_API_KEY_ENV = "SERPER_API_KEY"

# Live-spend gate: no experiment path runs live unless RUN_LIVE=1.
def live_enabled() -> bool:
    return os.environ.get("RUN_LIVE", "0") == "1"
