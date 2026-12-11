from pathlib import Path
import sys


VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[1]
# The deployable service shares the research implementations and pinned artifacts.
sys.path.insert(0, str(ROOT / "research" / "runtime"))
