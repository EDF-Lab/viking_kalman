import sys
import pytest


def run_tests():
    """
    Launches the pytest test suite for the viking_kalman package.
    """
    print("Launching viking_kalman test suite...")

    args = ["-v", "-s", "tests/"]

    exit_code = pytest.main(args)

    if exit_code == 0:
        print("\nAll tests passed successfully! You are ready for release.")
    else:
        print(
            f"\nTests failed with exit code {exit_code}. Please check the logs above."
        )

    sys.exit(exit_code)


if __name__ == "__main__":
    run_tests()
