"""Optional: py seed.py  (adds sample reports)   |   py seed.py --clear  (removes them).
You can also do this with one click on the /staff page."""
import sys
from app import load_sample, clear_sample
if "--clear" in sys.argv: clear_sample(); print("Sample data removed.")
else: print("Added sample reports." if load_sample() else "Sample data already present.")
