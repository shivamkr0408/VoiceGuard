PYTHON ?= python
IMAGE_NAME ?= voiceguard:0.1.0

.PHONY: install lint test run bench ui docker

install:
	$(PYTHON) -m pip install -r requirements.txt

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests
	$(PYTHON) -m mypy src tests

test:
	$(PYTHON) -m pytest

run:
	$(MAKE) install
	$(PYTHON) -m src.cli run --n 10000 --seed 42

bench:
	$(MAKE) install
	$(PYTHON) -m src.cli bench --n 100000 --seed 42

ui:
	$(PYTHON) -m streamlit run src/dashboard.py --server.headless true --server.address 127.0.0.1

docker:
	docker build -t $(IMAGE_NAME) .
