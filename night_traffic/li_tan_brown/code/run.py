"""Select one image and run Li–Tan–Brown."""

import sys
from pathlib import Path

if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from night_traffic.enhance import main

    main()
