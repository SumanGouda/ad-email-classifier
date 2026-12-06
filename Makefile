PYTHON ?= python
DB     := sqlite:///mlflow.db

.PHONY: install dataset train test ui delete-run clean-cache

install:
	$(PYTHON) -m pip install -r requirements.txt

dataset:
	$(PYTHON) -m core.build_dataset

train:
	$(PYTHON) -m core.build_model

test:
	$(PYTHON) -m pytest tests

ui:
	mlflow ui --backend-store-uri $(DB)

# usage: make delete-run RUN_ID=<run_id>
delete-run:
	mlflow gc --backend-store-uri $(DB) --run-ids $(RUN_ID)

clean-cache:
	$(PYTHON) -c "import shutil; shutil.rmtree('.cache', ignore_errors=True)"
