.PHONY: install data train api dashboard test lint

install:
	python -m pip install -e ".[dev]"

data:
	python scripts/download_data.py
train:
	python scripts/train.py
api:
	uvicorn turbineops.api:app --reload

dashboard:
	streamlit run dashboard/app.py

test:
	pytest -q

lint:
	ruff check src scripts dashboard tests
