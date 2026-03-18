import os
import sys
from pathlib import Path

# Ensure backend root (containing 'app') is on sys.path
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Disable OpenAI usage during tests for determinism
os.environ.pop("OPENAI_API_KEY", None)
