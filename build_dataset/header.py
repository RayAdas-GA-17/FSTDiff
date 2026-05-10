import sys
from pathlib import Path

this_file = Path(__file__).resolve()
sys.path.append(str(this_file.parent.parent))

if __name__ == "__main__":
    print(sys.path)
