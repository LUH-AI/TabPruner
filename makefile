PYTHON = python3
VENV = .venv

REQ_CPU = requirements_cpu.txt
REQ_GPU = requirements_gpu.txt

PIP = $(VENV)/bin/pip
PY  = $(VENV)/bin/python

.PHONY: venv cpu gpu clean

venv:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip

cpu: venv
	$(PIP) install -r $(REQ_CPU)

gpu: venv
	$(PIP) install -r $(REQ_GPU)

clean:
	rm -rf $(VENV)
