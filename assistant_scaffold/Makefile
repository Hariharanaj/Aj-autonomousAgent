PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

run:
	PYTHONPATH=src $(PYTHON) -m uvicorn aj_assistant.api.server:app --host 127.0.0.1 --port 8010 --reload

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

lint:
	PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -c "import ast; from pathlib import Path; [ast.parse(path.read_text(encoding='utf-8'), filename=str(path)) for path in Path('src').rglob('*.py')]"
