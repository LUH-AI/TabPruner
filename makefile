# Cross-platform Makefile
# Usage:
#   make install
#   make cli ARGS="--help"
#   make exp
#   make clean

VENV := .venv

ifeq ($(OS),Windows_NT)
	PYTHON := py -3
	VENV_PY := $(VENV)/Scripts/python.exe
	PIP := $(VENV_PY) -m pip
	RM := rmdir /S /Q
else
	PYTHON := python3
	VENV_PY := $(VENV)/bin/python
	PIP := $(VENV_PY) -m pip
	RM := rm -rf
endif

.PHONY: venv install cli exp run freeze clean

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt

run: cli

cli: install
	$(VENV_PY) cli.py $(ARGS)

exp: install
	$(VENV_PY) experimenter_runner.py

freeze: install
	$(PIP) freeze > requirements.lock.txt

clean:
	-$(RM) $(VENV)
