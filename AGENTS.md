# PROJECT KNOWLEDGE BASE

**Generated:** 2026-01-18
**Status:** Greenfield - Requirements Phase

## OVERVIEW
Deep research AI agent system for collecting and synthesizing information from local multi-modal knowledge bases and web search.

## STRUCTURE
```
./
└── whatWeWant.md    # Project requirements (Chinese)
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Project requirements | whatWeWant.md | Core specifications in Chinese |

## ARCHITECTURE VISION

### Core Components
- **Local Multi-modal Knowledge Base**: GraphRag/RagFlow-inspired document indexing
- **Web Search Integration**: SearXNG + Firecrawl (configurable baseURL)
- **LLM Providers**: OpenAI-compatible, SiliconFlow, local Ollama
- **Multi-Agent System**: Workflow orchestration for complex research tasks

### Advanced Research Features
- Query rewriting
- ReRank for result quality
- Todo-list for task tracking
- Step-by-step reflection
- Goal/result achievement judgment

### Non-Functional Requirements
- **Observability**: Full tracing and monitoring
- **Maintainability**: Clean architecture patterns
- **Robustness**: Error handling and recovery

## STACK DECISION PENDING
Language/framework not yet chosen. Likely candidates:
- **Python**: Best for AI/ML ecosystem (LangChain, LlamaIndex)
- **TypeScript**: Best for web integrations and observability tooling

## NOTES
- Requirements document is in Chinese
- All search tools support local deployment via configurable baseURL
- Focus on high-quality information synthesis through multi-agent collaboration
