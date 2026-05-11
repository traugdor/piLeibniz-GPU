import math
import multiprocessing
import sys
import time
import traceback

CORRECT_DIGITS_CAP = 15


def _format_n(n: int) -> str:
    """Format a large integer with comma separators."""
    return f"{n:,}"


def _correct_digits(computed: float) -> int:
    """Return the count of leading correct decimal digits vs math.pi."""
    error = abs(computed - math.pi)
    if error == 0.0:
        return CORRECT_DIGITS_CAP
    return min(CORRECT_DIGITS_CAP, max(0, round(-math.log10(error))))


def _print_result(computed: float, elapsed: float) -> None:
    """Print the π approximation with accuracy and timing metrics."""
    digits = _correct_digits(computed)
    error = abs(computed - math.pi)
    print(f"\nπ ≈ {computed:.10f}  (computed)")
    print(f"π =  {math.pi:.10f}  (reference)")
    print(f"error:  {error:.2e}")
    print(f"correct digits: {digits}")
    print(f"elapsed: {elapsed:.3f}s")


def _prompt_depth() -> int | None:
    """Prompt the user for depth N.

    Returns None when the user enters 0 (exit signal).
    Re-prompts on invalid input (floats, negatives, non-numeric strings).
    Returns a positive int otherwise.
    """
    while True:
        raw = input("\nEnter depth N (0 to exit): ").strip()
        if raw == "0":
            return None
        if "." in raw:
            print(f"  Invalid input: enter an integer, not a float.")
            continue
        try:
            n = int(raw)
        except ValueError:
            print(f"  Invalid input '{raw}': enter a non-negative integer.")
            continue
        if n < 0:
            print(f"  Invalid input {n}: must be non-negative.")
            continue
        return n


def main() -> None:
    """Run the pi_calculator REPL: detect hardware, prompt for depth, print results."""
    import detect

    backend = detect.detect_backend()
    backend_name = backend.__name__.split(".")[-1].upper()

    while True:
        n = _prompt_depth()
        if n is None:
            print("Goodbye.")
            break

        from utils.chunker import get_chunks
        from utils.progress import ProgressTracker

        backend_key = backend.__name__.split(".")[-1]
        _, num_chunks = get_chunks(n, backend_key)
        tracker = ProgressTracker(num_chunks)

        print(f"\nComputing π to depth {_format_n(n)} on {backend_name}...")
        start = time.perf_counter()
        try:
            result = backend.compute(n, tracker)
        except Exception:
            traceback.print_exc()
            print(
                "\nFatal error in GPU backend — exiting. "
                "Address the above exception before retrying."
            )
            sys.exit(1)
        elapsed = time.perf_counter() - start

        _print_result(result, elapsed)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
