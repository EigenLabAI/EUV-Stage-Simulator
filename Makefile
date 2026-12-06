PY ?= python

.PHONY: install build test e2e lint format validate demo app studies

install:      ## editable install with dev tools (pytest, ruff, streamlit, playwright)
	$(PY) -m pip install -e ".[dev]"

build:        ## wheel + sdist into dist/
	$(PY) -m pip wheel --no-deps -w dist .

lint:         ## ruff lint + format check
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

test:         ## physics, CLI and Streamlit (AppTest) tests
	$(PY) -m pytest -q

e2e:          ## browser end-to-end tests (needs: playwright install chromium)
	$(PY) -m pytest -m e2e -q

validate:     ## validation suite
	$(PY) -m euv_stage validate

demo:         ## PID with feedforward, and MPC -> runs/
	$(PY) -m euv_stage run --config configs/default.yaml --out runs/default
	$(PY) -m euv_stage run --config configs/mpc.yaml --out runs/mpc

app:          ## interactive front end
	streamlit run app/streamlit_app.py

studies:      ## every README table and figure
	$(PY) experiments/stage_studies.py
