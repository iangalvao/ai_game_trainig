PY=python
VENV?=.venv
ACT=. $(VENV)/bin/activate

setup:
	python -m venv $(VENV) && $(ACT) && pip install -U pip && pip install -r requirements.txt

fmt:
	ruff format . && ruff check --fix . || true

test:
	$(PY) -m pytest -q

run-smoke:
	$(PY) -m scripts.smoke_env

train:
	$(PY) -m scripts.train

eval:
	$(PY) -m scripts.eval checkpoints/model.zip || true
