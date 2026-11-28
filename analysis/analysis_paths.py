"""Put every role subfolder of analysis/ on sys.path, so that its modules import by their bare name.

    sys.path.insert(0, str(ROOT / "analysis"))
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    import analysis_paths  # noqa: F401
    import stack           # analysis/representation/stack.py
"""
import sys
from pathlib import Path

SUBFOLDERS = ('representation', 'measures', 'hypotheses', 'readout', 'experiments')
HERE = Path(__file__).resolve().parent

for _name in reversed(SUBFOLDERS):
    _p = str(HERE / _name)
    if _p not in sys.path:
        sys.path.insert(0, _p)
