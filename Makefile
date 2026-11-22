.PHONY: help install data eda preprocess part1 part2 test report all clean

PYTHON ?= python3

help:
	@echo "Comandos disponíveis:"
	@echo "  make install  - Instala as dependências do projeto (requirements.txt)"
	@echo "  make preprocess - Gera as tabelas do protocolo de particionamento e CV (Parte 1)"
	@echo "  make part1    - Executa o pipeline de Aprendizado Supervisionado e Ensembles (Parte 1)"
	@echo "  make part2    - Executa os experimentos de Computação Natural: AG, BPSO e CLONALG (Parte 2)"
	@echo "  make test     - Executa os testes automatizados (avaliador, restrições e algoritmos)"
	@echo "  make report   - Compila o Relatório Técnico final em PDF (reports/relatorio.pdf)"
	@echo "  make all      - Executa testes, Parte 1 e Parte 2 completos"
	@echo "  make clean    - Remove arquivos temporários e caches Python"

install:
	$(PYTHON) -m pip install -r requirements.txt

preprocess:
	$(PYTHON) -m src.supervised.preprocess

part1:
	$(PYTHON) -m src.supervised.train_models

part2:
	$(PYTHON) -m src.optimization.experiment

test:
	$(PYTHON) -m pytest tests/ -v

report:
	$(PYTHON) reports/build_pdf.py

all: test part1 part2 report

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
