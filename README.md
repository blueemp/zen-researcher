# Zen Researcher

A deep research AI agent system for collecting and synthesizing information from local multi-modal knowledge bases and web search.

## Features

- **Multi-LLM Support**: OpenAI, SiliconFlow, and Ollama providers with configurable API keys and base URLs
- **Web Search Integration**: SearXNG for privacy-focused web search (with Firecrawl support)
- **Query Rewriting**: Automatic query optimization for better search results
- **Result ReRanking**: AI-powered relevance scoring of search results
- **Multi-Step Research**: Iterative search with reflection and expansion
- **Local Knowledge Base (RAG)**: Document indexing and retrieval for local knowledge
- **TodoList Tracking**: Progress tracking for research tasks
- **Step-by-Step Reflection**: Deep quality assessment of research steps
- **Goal Achievement Judgment**: Automated evaluation of research quality
- **Observability**: Structured logging with rich console output
- **Docker Support**: Complete containerized deployment with SearXNG

## Quick Start

### Local Development

1. **Install dependencies:**
```bash
pip install -e ".[dev]"
```

2. **Configure environment:**
```bash
cp .env.example .env
# Edit .env with your API keys
```

3. **Run tests:**
```bash
pytest
```

4. **Execute research query:**
```bash
zen-researcher research "machine learning algorithms"
```

### Docker Deployment

1. **Start services:**
```bash
docker-compose up -d
```

2. **Run research:**
```bash
docker-compose exec zen-researcher zen-researcher research "your query"
```

3. **View logs:**
```bash
docker-compose logs -f
```

## CLI Commands

```bash
# Research with web search
zen-researcher research "quantum computing applications"

# Research with knowledge base
zen-researcher research "machine learning" --use-kb

# Index a document into knowledge base
zen-researcher index README.md

# Search knowledge base
zen-researcher search-kb "machine learning"

# View knowledge base statistics
zen-researcher kb-stats

# Test configuration
zen-researcher test

# Verbose output
zen-researcher -v research "blockchain consensus"
zen-researcher -vv research "neural network optimization"
```

## Configuration

### LLM Provider

Set `LLM_PROVIDER` in `.env`:

- `openai` - Requires `LLM_OPENAI_API_KEY`
- `siliconflow` - Requires `LLM_SILICONFLOW_API_KEY`
- `ollama` - Requires local Ollama installation

### Search Engine

SearXNG is enabled by default. Configure:
- `SEARCH_SEARXNG_BASE_URL` - SearXNG instance URL
- `SEARCH_MAX_RESULTS` - Number of results per search

### Knowledge Base

The knowledge base supports:
- **Document Types**: TEXT, MARKDOWN, PDF, CODE, HTML
- **Chunking**: Automatic content chunking for better retrieval
- **Search**: Semantic similarity search

## Architecture

```
src/zen_researcher/
├── agents/       # Research agents and workflows
│   ├── research.py    # Core research agent with reflection & goal judgment
├── config/       # Configuration management
│   └── settings.py    # Environment-based config
├── llm/          # LLM provider abstractions
│   └── provider.py    # OpenAI, SiliconFlow, Ollama
├── search/       # Web search adapters
│   └── engine.py     # SearXNG, Firecrawl
├── knowledge/     # Local multi-modal knowledge base
│   └── base.py      # Document indexing & retrieval
├── workflows/     # Workflow orchestration
│   ├── todolist.py   # Task tracking
│   └── multi_agent.py # Multi-agent collaboration
└── utils/        # Logging and utilities
    └── logging.py    # Structured logging
```

## Development

### Run Tests

```bash
# Unit tests
pytest tests/unit/

# Integration tests
pytest tests/integration/

# All tests
pytest

# With coverage
pytest --cov=src/zen_researcher
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint code
ruff check src/ tests/

# Type check
mypy src/
```

## Roadmap

- [x] Phase 1: Core research agent (web search + LLM)
- [x] Phase 2: Knowledge base (RAG)
- [x] Phase 3: Multi-agent workflows
- [x] Phase 4: Advanced features (todolist, reflection, goal judgment)
- [ ] Phase 5: GraphRAG integration
- [ ] Phase 6: Web UI and API

## License

MIT License

## Contributing

Contributions welcome! Please read AGENTS.md for project structure and conventions.
