# Zen Researcher

A deep research AI agent system for collecting and synthesizing information from local knowledge bases and web search.

## Features (Phase 1 - MVP)

- **Multi-LLM Support**: OpenAI, SiliconFlow, and Ollama providers
- **Web Search Integration**: SearXNG for privacy-focused web search (with Firecrawl support)
- **Query Rewriting**: Automatic query optimization for better search results
- **Result ReRanking**: AI-powered relevance scoring of search results
- **Multi-Step Research**: Iterative search with reflection and expansion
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

## Usage Examples

### Basic Research

```bash
zen-researcher research "quantum computing applications"
```

### Verbose Output

```bash
zen-researcher -v research "blockchain consensus algorithms"
```

### Debug Mode

```bash
zen-researcher -vv research "neural network optimization"
```

### Test Configuration

```bash
zen-researcher test
```

## Architecture

```
src/zen_researcher/
├── agents/       # Research agents and workflows
├── config/       # Configuration management
├── llm/          # LLM provider abstractions
├── search/       # Web search adapters
└── utils/        # Logging and utilities
```

## Development

### Run Tests

```bash
# Unit tests
pytest tests/unit/

# Integration tests
pytest tests/integration/

# With coverage
pytest --cov=src/zen_researcher
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint
ruff check src/ tests/

# Type check
mypy src/
```

## Roadmap

- [x] Phase 1: Core research agent (web search + LLM)
- [ ] Phase 2: Knowledge base (RAG/GraphRAG)
- [ ] Phase 3: Multi-agent workflows
- [ ] Phase 4: Advanced features (todolist, reflection, goal judgment)

## License

MIT License

## Contributing

Contributions welcome! Please read AGENTS.md for project structure and conventions.
