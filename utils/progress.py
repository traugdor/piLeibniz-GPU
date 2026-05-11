import math
import multiprocessing
import sys

PROGRESS_DOTS = 10


class ProgressTracker:
    """Thread- and process-safe progress tracker that prints dots to stdout."""

    def __init__(self, total_chunks: int) -> None:
        """Initialize tracker for the given total number of chunks."""
        if total_chunks <= 0:
            raise ValueError(f"total_chunks must be positive, got {total_chunks}")
        self._total = total_chunks
        self._completed = multiprocessing.Value("i", 0)
        self._dots_printed = multiprocessing.Value("i", 0)

    def tick(self) -> None:
        """Record one completed chunk; print a dot if a threshold is crossed."""
        with self._completed.get_lock():
            self._completed.value += 1
            completed = self._completed.value
            dots_target = math.floor(completed / self._total * PROGRESS_DOTS)

        with self._dots_printed.get_lock():
            current = self._dots_printed.value
            new_dots = dots_target - current
            if new_dots > 0:
                self._dots_printed.value = dots_target
                sys.stdout.write("." * new_dots)
                sys.stdout.flush()

    def done(self) -> None:
        """Print the completion marker."""
        sys.stdout.write(" done\n")
        sys.stdout.flush()
