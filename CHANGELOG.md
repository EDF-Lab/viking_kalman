# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-05-04 (Open Source Release)

### Added
- **Dynamic C-Extension Compilation:** Refactored `setup.py` to dynamically build the `viking_kalman.grid` extension from C source files during installation, replacing the need for pre-compiled binaries.
- **Graceful Fallback Installation:** Implemented a custom `optional_build_ext` class in `setup.py` that seamlessly falls back to the pure-Python implementation if a C-compiler is missing or fails, ensuring the installation always succeeds.
- **Developer Experience:** Added `CONTRIBUTING.md` with guidelines for local development, `ruff` formatting, and testing strategies. 
- **Automated Testing:** Added `launch_test.py` for automated `pytest` execution.
- **CI/CD:** Automated pre-compiled wheel distribution via `cibuildwheel` across Windows, macOS, and Linux.
- **C-Extension Error Handling:** The C-API wrapper now safely catches GSL solver failures and allocation issues, propagating them back to the user as standard Python `RuntimeError` and `MemoryError` exceptions instead of crashing the interpreter.
- **Numerical Stability:** Added strict `NaN` value checks within the C-level iterative grid search to prevent optimization loops from breaking on invalid log-likelihood computations.

### Changed
- **License Alignment:** Updated the project license to GNU Lesser General Public License v3 (LGPLv3) to inherit and respect the licensing of the original R package.
- **Packaging:** Simplified `pyproject.toml` and updated `MANIFEST.in` to include C source files instead of `.pyd` binaries.

### Fixed
- **Memory Leaks:** Completely overhauled memory management in `iterative_grid_search.c` and `loglik.c` using a strict `goto cleanup` pattern, ensuring all dynamically allocated C-arrays are freed properly after Python dictionaries are returned

## [0.0.2] - Internship Phase (Performance & Packaging)

### Added
- **C-Extension Optimizations:** Implemented highly optimized C versions of the `iterative_grid_search` and `loglik` functions to drastically reduce computation time.
- **Dynamic Dispatcher:** Added a platform and version-aware router that automatically selected the correct C-extension or defaulted to a pure-Python fallback.
- **Dependencies:** Explicitly defined package dependencies (`scipy`, `matplotlib`, `pandas`) and restricted NumPy to `<2` to ensure C-API compatibility.

### Changed
- **Type Safety in Kalman Filter:** Ensured `theta` is explicitly cast to a NumPy array in `kalman_filtering` to prevent type mismatches when interfacing with C code.
- **Plotting Improvements:** Enhanced the `StateSpaceModel` `.plot()` method with tighter `matplotlib` integration and compatibility with `pandas` DataFrames for column names.

## [0.0.1] - Initial Student Project Phase

### Added
- **Initial Python Translation:** Foundational translation of the R `viking` package into Python.
- **Core Algorithms:** Kalman Filtering and Smoothing, Expectation-Maximization (EM), Iterative Grid Search, and the VIKING algorithm.
- **State-Space Model API:** First implementation of the `StateSpaceModel` class with `.predict()` and `.plot()` methods.
- **Testing:** Initial test scripts to validate EM functionality against simulated and real data.