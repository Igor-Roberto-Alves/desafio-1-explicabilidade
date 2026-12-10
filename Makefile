CONFIG ?= configs/default.yaml

.PHONY: setup all quick test explain docs clean
setup:   ## instala o ambiente
	uv sync
all:     ## roda o pipeline completo
	uv run python -m xai.run_all --config $(CONFIG)
quick:   ## versão rápida para demo
	uv run python -m xai.run_all --config $(CONFIG) --quick
test:
	uv run pytest -q
explain: ## explica uma solicitação: make explain ID=S0006518
	uv run python -m xai.explicar --id $(ID)
docs:    ## recompila REPORT.pdf e DOCUMENTACAO.pdf a partir de outputs/ (requer Typst)
	typst compile --root . docs/report/report.typ REPORT.pdf
	typst compile --root . docs/documentacao/documentacao.typ DOCUMENTACAO.pdf
clean:
	rm -rf outputs/figures/* outputs/tables/* outputs/logs/*
