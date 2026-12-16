.PHONY: install test lint data backtest forecast app all

install:
	pip install -r requirements.txt
	pip install -e .

test:
	python -m pytest -q

lint:
	ruff check src scripts tests app

data:
	python scripts/fetch_data.py

backtest:
	python scripts/run_backtest.py

forecast:
	python scripts/make_forecast.py

app:
	streamlit run app/streamlit_app.py

all: test backtest forecast
