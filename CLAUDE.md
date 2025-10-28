# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository implements "Generative Agents: Interactive Simulacra of Human Behavior" - a simulation framework where AI-powered agents with believable human behaviors interact in a virtual environment called "Smallville". The system uses LLMs (via OpenAI API) to power agent cognition, memory, and social interactions.

## Architecture

The project has a **client-server architecture** with two main components:

### Frontend Server (Django)
- **Location**: `environment/frontend_server/`
- Serves the visual game environment and handles rendering
- Stores simulation state in `storage/` (active simulations) and `compressed_storage/` (demos)
- Contains environment assets (maps, character sprites) in `static_dirs/assets/`

### Backend Server (Simulation Engine)
- **Location**: `reverie/backend_server/`
- Core simulation logic managed by `ReverieServer` class in `reverie.py`
- Each agent is a `Persona` instance with:
  - **Spatial memory** (`s_mem`): Tree structure of known locations/objects
  - **Associative memory** (`a_mem`): Memory stream of events, thoughts, and conversations (stored as `ConceptNode` instances with embeddings)
  - **Scratch memory**: Short-term working memory for current state
  - **Cognitive modules** in `persona/cognitive_modules/`:
    - `perceive.py`: Sensory input from environment
    - `retrieve.py`: Fetches relevant memories
    - `plan.py`: Long-term (daily) and short-term planning
    - `reflect.py`: Generates higher-order thoughts
    - `execute.py`: Converts plans to actions
    - `converse.py`: Handles agent-to-agent dialogue

### Key Concepts
- **Time**: 1 step = 10 seconds of game time (configurable via `sec_per_step`)
- **Terminology**: The code uses "persona" and "reverie" internally (legacy terms from 2022), though the paper calls them "generative agents"
- **Simulation forking**: All simulations fork from a base simulation, which contains initial persona states and environment setup

## Common Commands

### Initial Setup
```bash
# Install dependencies (Python 3.9.12 recommended)
pip install -r requirements.txt

# Create utils.py file in reverie/backend_server/
# Must contain: openai_api_key, key_owner, and path configurations
# See README.md Step 1 for the template
```

### Running a Simulation

**Start the environment server** (from `environment/frontend_server/`):
```bash
python manage.py runserver
```
Access at: http://localhost:8000/

**Start the simulation server** (from `reverie/backend_server/`):
```bash
python reverie.py
```
- Enter fork simulation name (e.g., `base_the_ville_isabella_maria_klaus` for 3-agent sim)
- Enter new simulation name (e.g., `test-simulation`)

**Interactive commands** (at "Enter option:" prompt):
- `run <step-count>` - Run simulation for N steps (e.g., `run 100`)
- `save` - Save current progress
- `fin` - Save and exit
- `exit` - Exit without saving (deletes current sim)
- `print persona schedule <FirstName LastName>` - View agent's decomposed schedule
- `print all persona schedule` - View all agents' schedules
- `print current time` - Show simulation time and step count
- `call -- load history the_ville/<file>.csv` - Load agent history from CSV

### Viewing Simulations

**Replay** (for debugging):
```
http://localhost:8000/replay/<sim-name>/<step>/
```

**Demo** (with proper character sprites):
1. Compress simulation first:
```python
# In reverie/compress_sim_storage.py
compress("<simulation-name>")
```
2. View at:
```
http://localhost:8000/demo/<sim-name>/<step>/<speed>/
```
Speed: 1 (slowest) to 5 (fastest)

**Example URLs**:
- http://localhost:8000/replay/July1_the_ville_isabella_maria_klaus-step-3-20/1/
- http://localhost:8000/demo/July1_the_ville_isabella_maria_klaus-step-3-20/1/3/

## Storage Structure

- **Active simulations**: `environment/frontend_server/storage/<sim-name>/`
  - `environment/` - Environment state JSON files (one per step)
  - `movement/` - Agent movement JSON files (one per step)
  - `personas/<name>/bootstrap_memory/` - Agent memory states
  - `reverie/meta.json` - Simulation metadata
- **Compressed demos**: `environment/frontend_server/compressed_storage/`
- **Base simulations**: Used as templates for forking
  - `base_the_ville_n25` - 25 agents
  - `base_the_ville_isabella_maria_klaus` - 3 agents (Isabella Rodriguez, Maria Lopez, Klaus Mueller)

## Important Notes

- **API Rate Limits**: OpenAI API can hang at hourly rate limits - save simulations frequently
- **utils.py**: Must be created manually in `reverie/backend_server/` with OpenAI API key (never commit this file)
- **Map Editing**: Use [Tiled](https://www.mapeditor.org/) map editor to modify environments
- **Agent History**: Custom agent initialization can be loaded from CSV files in `environment/frontend_server/static_dirs/assets/the_ville/`
