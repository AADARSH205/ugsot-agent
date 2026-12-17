.PHONY: build test lint check-nim dry-run benchmark-fixtures benchmark benchmark-compare

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy

build:
	./setup.sh

test:
	$(PYTEST) -v

lint:
	$(RUFF) check agent tests
	$(RUFF) format --check agent tests
	$(MYPY) agent tests
	swiftc -O -warnings-as-errors native/ui_helper.swift -o bin/ui_helper
	swiftc -O -warnings-as-errors native/ugsot_overlay.swift -o bin/ugsot_overlay

check-nim:
	$(PYTHON) -c "import os, requests; k=os.environ.get('NVIDIA_API_KEY','').strip(); assert k, 'NVIDIA_API_KEY is not set'; r=requests.get('https://integrate.api.nvidia.com/v1/models', headers={'Authorization': f'Bearer {k}'}, timeout=10); r.raise_for_status(); vl=[m['id'] for m in r.json().get('data',[]) if 'vl' in m['id'].lower() or 'nemotron-3.5' in m['id'].lower()]; print('NIM OK. Models:', ', '.join(sorted(vl)[:8]))"

dry-run:
	$(PYTHON) -m agent.runner --goal "Inspect current screen and propose next step" --target "uGSOT Student" --dry-run --debug-replay --max-steps 1

benchmark-fixtures:
	$(PYTHON) tests/generate_replay_cases.py

benchmark:
	$(PYTHON) tests/replay_benchmark.py

benchmark-compare:
	@test -n "$(MODELS)" || (echo "Usage: make benchmark-compare MODELS=\"model1,model2\"" >&2; exit 2)
	$(PYTHON) tests/replay_benchmark.py --models "$(MODELS)"
