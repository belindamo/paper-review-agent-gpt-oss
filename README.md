# Paper Review Agent

An AI-powered research paper review system that provides comprehensive academic reviews using DSPy React agents with MCP (Model Context Protocol) tool integration.

## Features

- **Automated Paper Reviews**: Generate detailed, structured reviews following academic standards (NeurIPS format)
- **Search Integration**: Uses Exa search API through MCP to find related work and verify claims
- **Structured Output**: Returns reviews in JSON format with all standard review components
- **Flexible Model Support**: Works with Ollama and other language models supported by DSPy

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd paper-review-agent-gpt-oss
```

2. Install dependencies using uv:
```bash
uv sync
```

## Configuration

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. (optional) Add your Exa API key to the `.env` file:
```
EXA_API_KEY=your_api_key_here
```

Note: The agent will work without an Exa API key but will have limited search capabilities.

## Usage

Run the review agent with the example paper:
```bash
uv run python review_agent.py
```

### Using in Your Own Code

```python
from review_agent import ReviewAgent
import asyncio

# Initialize the agent
agent = ReviewAgent(model_name="ollama_chat/gpt-oss:20b")

# Review a paper
paper_text = """Your paper content here..."""
review = agent.review_paper(paper_text)
print(review)
```

## Review Output Format

The agent generates reviews with the following components:

```json
{
    "Summary": "Brief summary of the paper and its contributions",
    "Strengths": ["Strength 1", "Strength 2"],
    "Weaknesses": ["Weakness 1", "Weakness 2"],
    "Originality": "Assessment of novelty",
    "Quality": "Technical soundness",
    "Clarity": "Writing quality",
    "Significance": "Impact assessment",
    "Questions": ["Question 1", "Question 2"],
    "Limitations": ["Limitation 1", "Limitation 2"],
    "Ethical_Concerns": false,
    "Soundness": 3,
    "Presentation": 3,
    "Contribution": 3,
    "Overall": 6,
    "Confidence": 3,
    "Decision": "Accept or Reject"
}
```

### Rating Guidelines

- **Soundness/Presentation/Contribution**: 1=poor, 2=fair, 3=good, 4=excellent
- **Overall**: 1-3=reject, 4-5=borderline, 6-7=accept, 8-10=strong accept
- **Confidence**: 1=low, 2=medium, 3=high, 4=very high, 5=absolute
- **Decision**: Binary decision - "Accept" or "Reject"

## Requirements

- Python 3.11 or higher
- Ollama (for local model) or OpenAI API key
- Exa API key (optional, for enhanced search capabilities)

## Dependencies

- `dspy[mcp]`: DSPy framework with MCP support for React agents
- `python-dotenv`: Environment variable management
- `fastapi`, `uvicorn`: Web API framework (for future API endpoint)
- `httpx`, `openai`: HTTP and API clients

## Model Configuration

By default, the agent uses `ollama_chat/gpt-oss:20b`. You can change this by:

1. Passing a different model name to the constructor:
```python
agent = ReviewAgent(model_name="your_model_here")
```

2. Using the `set_model` method:
```python
agent.set_model("new_model_name")
```

## How It Works

1. The agent receives a research paper as text input
2. If configured with an Exa API key, it establishes an MCP connection for search tools
3. Uses DSPy React to iteratively analyze the paper, potentially searching for related work
4. Generates a structured review following academic standards
5. Returns the review in JSON format

## Troubleshooting

- **No Exa API Key**: The agent will still work but without search capabilities
- **Model Not Found**: Ensure Ollama is running and the model is pulled
- **MCP Connection Error**: The agent will fallback to running without tools

## License

MIT