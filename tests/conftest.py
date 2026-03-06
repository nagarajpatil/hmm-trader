# tests/conftest.py
import sys
import os

# Ensure project root is on path for all tests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# On Windows ARM64, pyarrow is only a stub. Prevent pandas 3.x from switching to
# Arrow-backed strings (ArrowStringArray) which requires a real pyarrow install.
try:
    import pandas as pd
    pd.options.future.infer_string = False
except Exception:
    pass
