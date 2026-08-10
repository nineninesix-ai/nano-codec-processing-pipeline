.PHONY: help setup run targets prep-noise check-targets clean check-env login

# Config files (override on the command line: make targets TARGETS_CFG=other.yaml)
CONFIG      ?= config.yaml
TARGETS_CFG ?= config_targets.yaml
LIMIT       ?=
SAMPLE      ?= 200

# Use bash instead of sh for source command
SHELL := /bin/bash

# Colors
RED    := \033[0;31m
YELLOW := \033[0;33m
GREEN  := \033[0;32m
CYAN   := \033[0;36m
BLUE   := \033[0;34m
BOLD   := \033[1m
RESET  := \033[0m
ORANGE := \033[38;2;245;129;12m

define BANNER
	@printf "\n"
	@printf "$(ORANGE)$(BOLD)    ███╗   ██╗ ██╗ ███╗   ██╗ ███████╗$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)    ████╗  ██║ ██║ ████╗  ██║ ██╔════╝$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)    ██╔██╗ ██║ ██║ ██╔██╗ ██║ █████╗  $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)    ██║╚██╗██║ ██║ ██║╚██╗██║ ██╔══╝  $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)    ██║ ╚████║ ██║ ██║ ╚████║ ███████╗$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)    ╚═╝  ╚═══╝ ╚═╝ ╚═╝  ╚═══╝ ╚══════╝$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)          ███╗   ██╗ ██╗ ███╗   ██╗ ███████╗ $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)          ████╗  ██║ ██║ ████╗  ██║ ██╔════╝ $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)          ██╔██╗ ██║ ██║ ██╔██╗ ██║ █████╗   $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)          ██║╚██╗██║ ██║ ██║╚██╗██║ ██╔══╝   $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)          ██║ ╚████║ ██║ ██║ ╚████║ ███████╗ $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)          ╚═╝  ╚═══╝ ╚═╝ ╚═╝  ╚═══╝ ╚══════╝ $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)              ██████╗  ██╗ ██╗  ██╗$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)             ██╔════╝  ██║ ╚██╗██╔╝$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)             ╚█████╗   ██║  ╚████╔╝$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)              ╚═══██╗  ██║  ██╔██╗ $(RESET)\n"
	@printf "$(ORANGE)$(BOLD)             ██████╔╝  ██║ ██╔╝ ██╗$(RESET)\n"
	@printf "$(ORANGE)$(BOLD)             ╚═════╝   ╚═╝ ╚═╝  ╚═╝$(RESET)\n"
	@printf "\n"
endef

# Ephemeral NVMe cache (optional): make run NVME=/opt/dlami/nvme
NVME ?=
HF_HOME_ARG  = $(if $(NVME),HF_HOME=$(NVME)/.cache/huggingface,)
# Read token from current HF_HOME (env var), fallback to default location
HF_TOKEN_VAL = $(shell cat "$${HF_HOME:-$$HOME/.cache/huggingface}/token" 2>/dev/null || echo "")
HF_TOKEN_ARG = $(if $(HF_TOKEN_VAL),HF_TOKEN=$(HF_TOKEN_VAL),)
HF_ENV       = $(HF_HOME_ARG) $(HF_TOKEN_ARG)

# Default target
help:
	$(BANNER)
	@printf "\n"
	@printf "$(BOLD)$(CYAN)╔══════════════════════════════════════════════════╗$(RESET)\n"
	@printf "$(BOLD)$(CYAN)║     NanoCodec Audio Dataset Processing Pipeline  ║$(RESET)\n"
	@printf "$(BOLD)$(CYAN)╚══════════════════════════════════════════════════╝$(RESET)\n"
	@printf "\n"
	@printf "$(BOLD)$(BLUE)Available commands:$(RESET)\n"
	@printf "  $(GREEN)make setup$(RESET)              - Create virtual environment and install dependencies\n"
	@printf "  $(GREEN)make login$(RESET)              - Authenticate with HuggingFace\n"
	@printf "  $(GREEN)make run$(RESET)                - Run audio processing pipeline (main.py)\n"
	@printf "  $(GREEN)make clean$(RESET)              - Remove generated files (shards, logs, cache)\n"
	@printf "  $(GREEN)make check-env$(RESET)          - Check environment and GPU availability\n"
	@printf "\n"
	@printf "$(BOLD)$(BLUE)Targets pipeline (ECAPA + augmented references):$(RESET)\n"
	@printf "  $(GREEN)make prep-noise$(RESET)         - Download MUSAN/RIR and build the noise bank (once per machine)\n"
	@printf "  $(GREEN)make targets$(RESET)            - Build ecapa + aug_* columns (make_targets.py)\n"
	@printf "  $(GREEN)make check-targets$(RESET)      - Run the acceptance checks on the built dataset\n"
	@printf "\n"
	@printf "  Overrides: $(BOLD)CONFIG$(RESET), $(BOLD)TARGETS_CFG$(RESET), $(BOLD)LIMIT$(RESET) (smoke run), $(BOLD)SAMPLE$(RESET) (GPU re-embed count)\n"
	@printf "\n"
	@printf "$(BOLD)$(BLUE)NVMe cache (ephemeral machines):$(RESET)\n"
	@printf "  Set $(BOLD)NVME$(RESET) to redirect HF cache to fast ephemeral storage.\n"
	@printf "  Token is read automatically from ~/.cache/huggingface/token\n"
	@printf "  $(GREEN)make run$(RESET) $(YELLOW)NVME=/opt/dlami/nvme$(RESET)\n"
	@printf "\n"
	@printf "$(BOLD)$(BLUE)Examples:$(RESET)\n"
	@printf "  $(CYAN)make setup$(RESET)\n"
	@printf "  $(CYAN)make login$(RESET)\n"
	@printf "  $(CYAN)make run$(RESET)\n"
	@printf "  $(CYAN)make run NVME=/opt/dlami/nvme$(RESET)\n"
	@printf "  $(CYAN)make prep-noise$(RESET)\n"
	@printf "  $(CYAN)make targets LIMIT=512$(RESET)\n"
	@printf "  $(CYAN)make check-targets SAMPLE=200$(RESET)\n"
	@printf "\n"

# Setup virtual environment and install dependencies
setup:
	@printf "🔧 Setting up virtual environment...\n"
	@if [ ! -f "requirements.txt" ]; then \
		printf "$(RED)$(BOLD)✗ Error:$(RESET) $(RED)requirements.txt not found$(RESET)\n"; \
		exit 1; \
	fi
	@python3 -m venv venv
	@venv/bin/pip install --upgrade pip
	@venv/bin/pip install -r requirements.txt
	@printf "✅ Setup complete!\n"

login:
	@printf "\n"
	@printf "$(BOLD)$(CYAN)╔══════════════════════════════════════════════════╗$(RESET)\n"
	@printf "$(BOLD)$(CYAN)║              HuggingFace Authentication          ║$(RESET)\n"
	@printf "$(BOLD)$(CYAN)╚══════════════════════════════════════════════════╝$(RESET)\n"
	@printf "\n"
	@if [ ! -d "venv" ]; then \
		printf "$(RED)$(BOLD)✗ Error:$(RESET) $(RED)Virtual environment not found (venv/).$(RESET)\n"; \
		printf "$(YELLOW)  Run '$(BOLD)make setup$(RESET)$(YELLOW)' first.$(RESET)\n"; \
		printf "\n"; \
		exit 1; \
	fi
	@printf "$(CYAN)  Configuring git credential helper...$(RESET)\n"
	@git config --global credential.helper store
	@printf "$(CYAN)  Launching HuggingFace login...$(RESET)\n"
	@printf "\n"
	@source venv/bin/activate && huggingface-cli login
	@printf "\n"
	@printf "$(GREEN)  ✓ HuggingFace authentication done$(RESET)\n"
	@printf "\n"
	@printf "$(BOLD)$(GREEN)╔══════════════════════════════════════════════════╗$(RESET)\n"
	@printf "$(BOLD)$(GREEN)║            ✓ Authentication complete!            ║$(RESET)\n"
	@printf "$(BOLD)$(GREEN)╚══════════════════════════════════════════════════╝$(RESET)\n"
	@printf "\n"

# Run audio processing pipeline
run:
	@if [ ! -d "venv" ]; then \
		printf "$(RED)$(BOLD)✗ Error:$(RESET) $(RED)Virtual environment not found (venv/).$(RESET)\n"; \
		printf "$(YELLOW)  Run '$(BOLD)make setup$(RESET)$(YELLOW)' first.$(RESET)\n"; \
		exit 1; \
	fi
	@printf "🚀 Starting NanoCodec audio processing pipeline...\n"
	@source venv/bin/activate && $(HF_ENV) python main.py
	@printf "✅ Pipeline completed!\n"

# Build the MUSAN / RIR bank used by reference augmentation (run once per machine)
prep-noise:
	@if [ ! -d "venv" ]; then \
		printf "$(RED)$(BOLD)✗ Error:$(RESET) $(RED)Virtual environment not found (venv/).$(RESET)\n"; \
		printf "$(YELLOW)  Run '$(BOLD)make setup$(RESET)$(YELLOW)' first.$(RESET)\n"; \
		exit 1; \
	fi
	@printf "📦 Preparing noise bank (MUSAN + RIRs)...\n"
	@source venv/bin/activate && $(HF_ENV) python scripts/prepare_noise.py \
		--config $(CONFIG) --targets-config $(TARGETS_CFG)
	@printf "✅ Noise bank ready!\n"

# Build ECAPA targets and augmented reference codes
targets:
	@if [ ! -d "venv" ]; then \
		printf "$(RED)$(BOLD)✗ Error:$(RESET) $(RED)Virtual environment not found (venv/).$(RESET)\n"; \
		printf "$(YELLOW)  Run '$(BOLD)make setup$(RESET)$(YELLOW)' first.$(RESET)\n"; \
		exit 1; \
	fi
	@printf "🎯 Building ECAPA targets and augmented references...\n"
	@source venv/bin/activate && $(HF_ENV) python make_targets.py \
		--config $(CONFIG) --targets-config $(TARGETS_CFG) \
		$(if $(LIMIT),--limit $(LIMIT),)
	@printf "✅ Targets pipeline completed!\n"

# Acceptance checks from make_dataset_plan.md section 7
check-targets:
	@printf "🔬 Verifying targets dataset...\n"
	@source venv/bin/activate && $(HF_ENV) python scripts/check_targets.py \
		--config $(CONFIG) --targets-config $(TARGETS_CFG) --sample $(SAMPLE)

# Clean generated files
clean:
	@printf "🧹 Cleaning generated files...\n"
	@rm -rf shards/
	@rm -rf __pycache__/
	@rm -rf utils/__pycache__/
	@rm -rf scripts/__pycache__/
	@rm -rf .pytest_cache/
	@rm -f *.log
	@printf "✅ Cleaned!\n"
	@printf "$(YELLOW)  Note: the noise bank and target shards are left in place —\n"
	@printf "  they are expensive to rebuild. Remove them by hand if needed.$(RESET)\n"

# Check environment and dependencies
check-env:
	@printf "🔍 Checking environment...\n"
	@printf "\n"
	@printf "Python version:\n"
	@source venv/bin/activate && python --version
	@printf "\n"
	@printf "CUDA devices:\n"
	@nvidia-smi --query-gpu=index,name,memory.total --format=csv
	@printf "\n"
	@printf "PyTorch and key packages:\n"
	@source venv/bin/activate && python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || printf "PyTorch not installed\n"
	@source venv/bin/activate && python -c "import datasets; print(f'datasets: {datasets.__version__}')" 2>/dev/null || printf "datasets not installed\n"
	@source venv/bin/activate && python -c "from omegaconf import OmegaConf; print(f'omegaconf: {OmegaConf.__version__}')" 2>/dev/null || printf "omegaconf not installed\n"
	@printf "\n"
	@printf "Disk space:\n"
	@df -h . | tail -1
	@printf "\n"
