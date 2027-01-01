# CSV Row Counter CLI Application (Day 01)

A beginner-friendly command-line Python application built for **Day 01** of the 20-Day AI/ML Internship Training Program. It demonstrates clean Python project structure, modular programming, type hints, `pathlib`, exception handling, unit testing with `unittest`, and Git readiness.

## Project Overview

The **CSV Row Counter CLI Application** accepts a path to a CSV file, validates the input path, reads the file safely using Python's built-in `csv` module, and reports the column headers along with the total number of non-empty data records (excluding the header row).

## Objectives

1. Set up a professional Python project structure.
2. Practice Python functions, package/module imports, exception handling, and type hints.
3. Work with structured CSV input files using `pathlib` and the built-in `csv` module.
4. Build a clean command-line interface (CLI) that handles invalid paths and empty files gracefully.
5. Verify behavior with automated unit tests using Python's `unittest` framework.
6. Prepare the project for clean GitHub submission.

## Technologies

- **Python 3.11+** (built-in `argparse`, `csv`, `pathlib`, `typing`, `unittest`)
- **VS Code**
- **Git & GitHub**
- **Virtual Environment (`venv`)**

## Project Structure

```text
Day_01/
│
├── data/
│   └── sample.csv          # Sample dataset (12 records)
│
├── src/
│   ├── __init__.py         # Marks src as a Python package & exports helpers
│   ├── calculator.py       # Core CSV validation & row-counting logic
│   └── main.py             # CLI argument parsing, output formatting, entry point
│
├── tests/
│   └── test_main.py        # Unit tests using Python unittest
│
├── requirements.txt        # Dependency note (standard library only)
└── README.md               # Project documentation
```

*(Shared `.gitignore` rules are maintained at the repository root: `../.gitignore`.)*

## Installation Instructions

1. **From the repository root, open the `Day_01` folder:**

   ```powershell
   cd Day_01
   ```

2. **Create a virtual environment (or activate the shared root `.venv` if present):**

   ```powershell
   python -m venv .venv
   ```

3. **Activate the virtual environment:**

   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies (optional check):**

   ```powershell
   pip install -r requirements.txt
   ```

   > This project uses only the Python standard library, so no external packages will be installed.

## Execution Commands

Run the commands from inside the `Day_01` directory:

- **Run with the default sample dataset (`data/sample.csv`):**

  ```powershell
  python -m src.main
  ```

- **Run with an explicit CSV file path:**

  ```powershell
  python -m src.main data/sample.csv
  ```

- **View CLI help:**

  ```powershell
  python -m src.main --help
  ```

- **Run the unit tests:**

  ```powershell
  python -m unittest discover -s tests -v
  ```

## Expected Output

### Running on `data/sample.csv`

```text
=== CSV Row Counter Report ===
File    : data\sample.csv
Columns : Name, Age, City, Salary (4)
Records : 12
```

### Running on an invalid/missing file

```text
Error: File not found: data\missing.csv
```

*(Exit code: `1`)*

### Running on an empty CSV file

```text
=== CSV Row Counter Report ===
File    : empty.csv
Status  : Empty file (no header or records found)
Records : 0
```

## Git Workflow Quick Reference

This project lives inside the shared training repository root (`../`). Run Git commands from the repository root so history stays unified across all days:

```bash
git status                       # Check tracked, untracked, and staged files
git add .                        # Stage all changes (respecting root .gitignore)
git commit -m "chore: reorganize Day 01 into dedicated folder"   # Save a snapshot
git log --oneline                # View commit history
```
