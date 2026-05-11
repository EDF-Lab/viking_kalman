# Contributing to Viking Kalman

First off, thank you for considering contributing to Viking Kalman.

## 🛠️ Development Setup

To contribute to the codebase, you will need to set up a local development environment.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/EDF-Lab/viking_kalman.git
   cd viking-kalman
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install development dependencies:**
   This will install testing tools and attempt to compile the C-extensions locally in editable mode.
   ```bash
   pip install -r requirements-dev.txt
   ```

   *"**Windows Developers:** Standard local installation will safely default to the pure-Python fallback. If you need to actively develop and compile the C-extensions locally, we highly recommend using Windows Subsystem for Linux (WSL). Otherwise, you can rely on the automated GitHub Actions pipeline to compile the C-code for you upon pushing."*

## 🧪 Testing Strategy

This package uses a dual-layer architecture (Optimized C-extensions with a pure-Python fallback). Our test suite is designed to ensure strict numerical parity with the original R implementation.

To run the test suite:
```bash
python launch_test.py
```
*Note: If you do not have a C compiler installed, the C-extension tests will gracefully show as `SKIPPED`, but the pure-Python fallback will still be rigorously tested.*


## 🧑‍💻 Code Style

We use `ruff` to maintain a consistent code style. Before submitting a pull request, please ensure your code is formatted correctly:

```bash
# To check for issues
ruff check .

# To auto-format your code
ruff format .
```

## 🚀 Submitting a Pull Request
1. Fork the repository and create your branch from `main`.
2. If you've added code that should be tested, add tests to the `tests/` directory.
3. Ensure the test suite passes (`pytest`).
4. Ensure your code passes the linter (`ruff format .`).
5. Issue the Pull Request!
