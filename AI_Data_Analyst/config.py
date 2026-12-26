"""Environment and model settings for the original TCS GenAI Lab integration."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

GENAI_API_KEY = os.getenv("GENAI_API_KEY")
BASE_URL = "https://genailab.tcs.in"
CHAT_MODEL = "azure/genailab-maas-gpt-4o"
EMBEDDING_MODEL = "azure/genailab-maas-text-embedding-3-large"

# Default preserves the original corporate environment behavior.
# Set GENAI_VERIFY_SSL=true in production with trusted certificates.
VERIFY_SSL = os.getenv("GENAI_VERIFY_SSL", "false").strip().lower() in {"true", "1", "yes"}
API_TIMEOUT = 120.0
