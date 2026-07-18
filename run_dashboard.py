"""
run_dashboard.py — Launch the News Alpha Agent dashboard
=========================================================
Usage:
    python run_dashboard.py

Then open: http://localhost:8000
"""

import sys
import subprocess
from pathlib import Path

# Ensure we can import dashboard.app
sys.path.insert(0, str(Path(__file__).parent))

try:
    import uvicorn
    from dashboard.app import app
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install fastapi uvicorn jinja2")
    sys.exit(1)

if __name__ == "__main__":
    print("=" * 55)
    print("  News Alpha Agent — Dashboard")
    print("=" * 55)
    print("  Open: http://localhost:8000")
    print("  Stop: Ctrl+C")
    print("=" * 55)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
