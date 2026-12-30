"""``python -m validmetrics``, for when the command itself is not on the path."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
