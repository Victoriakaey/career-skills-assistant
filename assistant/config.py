"""All tunable settings in one place. Environment variables override the defaults."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Seed data is read-only. Runtime state (enrollments, feedback) lives in STATE_DIR.
DATA_DIR = ROOT / "data"
STATE_DIR = Path(os.getenv("STATE_DIR", ROOT / ".state"))
TRACE_DIR = Path(os.getenv("TRACE_DIR", ROOT / "traces"))

# Any OpenAI-compatible endpoint works. Default: a local Ollama server.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")  # Ollama ignores it; hosted APIs need a real key
# career-qwen = qwen2.5:7b with a 16k context window, built from ./Modelfile.
# Plain qwen2.5:7b on Ollama silently truncates prompts beyond ~2k tokens.
LLM_MODEL = os.getenv("LLM_MODEL", "career-qwen")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "16384"))  # used to warn before silent truncation

# Hard limits enforced in code, never left to the model.
MAX_MODEL_CALLS_PER_TURN = 12     # stops a runaway tool-calling loop
MAX_SUBMIT_ATTEMPTS = 4           # recommendation validation retries
MAX_FORMAT_NUDGES = 2             # "you searched, now submit" reminders

# Recommendation shape required by the brief.
SKILL_COUNT = (3, 3)    # (min, max)
COURSE_COUNT = (2, 3)
ROLE_COUNT = (1, 2)

SEARCH_RESULT_LIMIT = 5

# Prompt-injection defense: a recommended role must share at least one skill with the
# employee. Set INJECTION_DEFENSE=off to see what happens without it.
INJECTION_DEFENSE = os.getenv("INJECTION_DEFENSE", "on").lower() != "off"
