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
	$(PYTHON) -c "from agent.nvidia_client import NvidiaChatClient; c=NvidiaChatClient(); models=c.available_models(); print('NIM OK. Model count:',len(models),'Configured model:',c.model); raise SystemExit(0 if c.model in models else 'Configured model is absent from catalog')"

dry-run:
	$(PYTHON) -m agent.runner --goal "Inspect current screen and propose next step" --target "uGSOT Student" --dry-run --debug-replay --max-steps 1

benchmark-fixtures:
	$(PYTHON) tests/generate_replay_cases.py

benchmark:
	$(PYTHON) tests/replay_benchmark.py

benchmark-compare:
	@test -n "$(MODELS)" || (echo "Usage: make benchmark-compare MODELS=\"model1,model2\"" >&2; exit 2)
	$(PYTHON) tests/replay_benchmark.py --models "$(MODELS)"

.PHONY: check-nim-vision
check-nim-vision:
	$(PYTHON) -m tests.check_nim_vision
