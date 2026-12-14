# Contributing to ML-Projects

Thank you for contributing! This repository prioritizes clarity, reproducibility, and verified metrics over bloated boilerplate.

## Local Development Setup

```bash
git clone https://github.com/vipin-dev3/ML-Projects.git
cd ML-Projects
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

For the showcase UI:
```bash
cd ui
npm ci
npm run dev
```

Optional pre-commit hooks:
```bash
pre-commit install
```

## Adding or Updating an ML Topic

Every topic folder must be self-contained (`Path(__file__).resolve().parent`) and follow:
```text
<Topic Name>/
├── README.md        # Definition & Intuition, Core Mechanics/Formulas, Trade-offs, Run Command
├── <topic>.py       # Self-contained runnable script
├── data/            # Local CSV dataset(s)
└── outputs/         # metrics.json ("status": "verified") + light-mode *.png charts
```

After updating any topic:
1. Run the topic script and verify `outputs/metrics.json` is updated.
2. Refresh the UI manifest: `python scripts/build_manifest.py`
3. Run quality checks before opening a PR:
   ```bash
   ruff check .
   pytest --cov --cov-report=term-missing
   cd ui && npm run build
   ```

## Commit Style

Please follow [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` new topic, script capability, or UI feature
- `fix:` bug fix or path/metric correction
- `docs:` study notes, README, or changelog updates
- `test:` test additions or coverage improvements
- `ci:` GitHub Actions or Dependabot configuration
- `chore:` dependency updates, linting, or repository hygiene
