"""Import-compatible alias for `monitoring.monitor`."""

from monitoring.monitor import *  # noqa: F401, F403
from monitoring.monitor import main

if __name__ == "__main__":
    main()
