import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

ORDERS_PATH = ROOT / "orders.json"
POLICY_MD = ROOT / "refund-policy.md"
DATA_DIR = ROOT / "data"
TRACE_DIR = DATA_DIR / "traces"
LEDGER_DB = DATA_DIR / "ledger.db"
EVAL_DIR = ROOT / "eval_results"

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
AGENT_VERSION = os.getenv("AGENT_VERSION", "v1-baseline")
PAYMENT_FAILURE_RATE = float(os.getenv("PAYMENT_FAILURE_RATE", "0.2"))
