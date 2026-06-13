.PHONY: install lint test test-cov ingest search clean

install:
	pip install -r requirements.txt

lint:
	ruff check .
	ruff format --check .

lint-fix:
	ruff check --fix .
	ruff format .

test:
	pytest

test-cov:
	pytest --cov=. --cov-report=term-missing

ingest:
	python main.py ingest

search:
	@read -p "Query: " q; python main.py search "$$q"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .coverage coverage.xml .pytest_cache
