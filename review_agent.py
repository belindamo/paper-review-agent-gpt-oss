import asyncio
import os
import json
from typing import Optional, Dict, Any
import dspy
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Load environment variables from .env file
load_dotenv()


class PaperReviewSignature(dspy.Signature):
    """You are an AI researcher reviewing a paper submitted to a prestigious ML venue.
    Be critical and cautious in your decision. Use the available search tools to find related work
    and verify claims. Provide a thorough, structured review following academic standards.
    
    Your review must include ALL of the following components in order:
    1. Summary: Brief summary of paper content and contributions
    2. Strengths: List of paper strengths  
    3. Weaknesses: List of paper weaknesses
    4. Originality: Novel contributions and differentiation from prior work
    5. Quality: Technical soundness and experimental rigor
    6. Clarity: Writing quality and organization
    7. Significance: Impact and importance to the field
    8. Questions: Clarifying questions for authors
    9. Limitations: Limitations and potential negative impacts
    10. Ethical Concerns: Any ethical issues
    11. Soundness: Rating 1-4 (poor, fair, good, excellent)
    12. Presentation: Rating 1-4 (poor, fair, good, excellent)
    13. Contribution: Rating 1-4 (poor, fair, good, excellent)
    14. Overall: Rating 1-10 (strong reject to award quality)
    15. Confidence: Rating 1-5 (low to absolute)
    16. Decision: Accept or Reject (no other options)
    
    Use search tools to:
    - Find related work to assess originality
    - Verify technical claims and methods
    - Check if similar work has been published
    - Understand the current state of the field
    """
    
    paper_text: str = dspy.InputField(desc="The full text of the research paper to review")
    comprehensive_review: str = dspy.OutputField(
        desc="A detailed JSON-formatted academic review following the exact structure specified"
    )


class ReviewAgent:
    """
    DSPy React agent for reviewing research papers with MCP tool integration
    """
    
    def __init__(self, model_name: str = "ollama_chat/gpt-oss:20b", exa_api_key: Optional[str] = None):
        """
        Initialize the ReviewAgent with DSPy and MCP integration
        
        Args:
            model_name: The language model to use
            exa_api_key: API key for Exa search (optional, will check env vars)
        """
        # Configure DSPy
        self.model_name = model_name
        dspy.configure(lm=dspy.LM(model_name))
        
        # Load API keys from environment with fallback
        self.exa_api_key = exa_api_key or os.getenv('EXA_API_KEY')
        if not self.exa_api_key:
            print("Warning: EXA_API_KEY not found. MCP search functionality will be limited.")
            print("Set it in .env file or pass it to the constructor.")
    
    def get_review_template(self) -> str:
        """Get the structured review template based on NeurIPS format"""
        return """
Please provide your review in the following JSON format:

```json
{
    "Summary": "Brief summary of the paper and its contributions",
    "Strengths": ["Strength 1", "Strength 2", "..."],
    "Weaknesses": ["Weakness 1", "Weakness 2", "..."],
    "Originality": "Assessment of novelty (1-4: low, medium, high, very high)",
    "Quality": "Technical soundness (1-4: low, medium, high, very high)",
    "Clarity": "Writing quality (1-4: low, medium, high, very high)",
    "Significance": "Impact assessment (1-4: low, medium, high, very high)",
    "Questions": ["Question 1", "Question 2", "..."],
    "Limitations": ["Limitation 1", "Limitation 2", "..."],
    "Ethical_Concerns": false,
    "Soundness": 3,
    "Presentation": 3,
    "Contribution": 3,
    "Overall": 6,
    "Confidence": 3,
    "Decision": "Accept or Reject"
}
```

Rating Guidelines:
- Soundness/Presentation/Contribution: 1=poor, 2=fair, 3=good, 4=excellent
- Overall: 1-3=reject, 4-5=borderline, 6-7=accept, 8-10=strong accept
- Confidence: 1=low, 2=medium, 3=high, 4=very high, 5=absolute
- Decision: Only "Accept" or "Reject" (no weak/borderline)

Be specific and constructive in your feedback. Use search tools to verify claims and find related work.
"""
    
    async def review_paper_async(self, paper_text: str) -> str:
        """
        Asynchronously review a research paper using DSPy React with MCP tools
        
        Args:
            paper_text: The full text of the research paper
            
        Returns:
            A comprehensive review of the paper in JSON format
        """
        # Add the review template to the paper text
        enhanced_prompt = paper_text + "\n\n" + self.get_review_template()
        
        # If no API key, run without MCP tools
        if not self.exa_api_key:
            print("Running without MCP tools (no Exa API key)")
            react_agent = dspy.ReAct(PaperReviewSignature, tools=[])
            result = await react_agent.acall(paper_text=enhanced_prompt)
            return self._format_review(result.comprehensive_review)
        
        # Create server parameters for Exa MCP
        server_params = StdioServerParameters(
            command="npx",
            args=["-y", "mcp-remote", f"https://mcp.exa.ai/mcp?exaApiKey={self.exa_api_key}"],
            env=dict(os.environ)
        )
        
        try:
            # Keep the MCP session alive during the entire agent execution
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    # Initialize the connection
                    await session.initialize()
                    
                    # List available tools
                    tools_response = await session.list_tools()
                    
                    # Convert MCP tools to DSPy tools
                    dspy_tools = []
                    for tool in tools_response.tools:
                        dspy_tool = dspy.Tool.from_mcp_tool(session, tool)
                        dspy_tools.append(dspy_tool)
                    
                    print(f"Connected to MCP with {len(dspy_tools)} tools available")
                    
                    # Create the React agent with MCP tools
                    react_agent = dspy.ReAct(PaperReviewSignature, tools=dspy_tools)
                    
                    # Execute the agent (session stays alive for tool calls)
                    result = await react_agent.acall(paper_text=enhanced_prompt)
                    
                    return self._format_review(result.comprehensive_review)
                    
        except Exception as e:
            print(f"Error with MCP tools: {e}")
            # Fallback to agent without tools
            react_agent = dspy.ReAct(PaperReviewSignature, tools=[])
            result = await react_agent.acall(paper_text=enhanced_prompt)
            return self._format_review(result.comprehensive_review)
    
    def _format_review(self, review_text: str) -> str:
        """
        Format and validate the review output
        
        Args:
            review_text: Raw review text from the agent
            
        Returns:
            Formatted JSON review
        """
        try:
            # Try to extract JSON if it's embedded in text
            if "```json" in review_text:
                start = review_text.find("```json") + 7
                end = review_text.find("```", start)
                json_str = review_text[start:end].strip()
            else:
                json_str = review_text
            
            # Parse and validate JSON
            review_dict = json.loads(json_str)
            
            # Ensure all required fields are present with defaults
            required_fields = {
                "Summary": "No summary provided",
                "Strengths": [],
                "Weaknesses": [],
                "Originality": "Not assessed",
                "Quality": "Not assessed",
                "Clarity": "Not assessed",
                "Significance": "Not assessed",
                "Questions": [],
                "Limitations": [],
                "Ethical_Concerns": False,
                "Soundness": 2,
                "Presentation": 2,
                "Contribution": 2,
                "Overall": 5,
                "Confidence": 2,
                "Decision": "Reject"
            }
            
            for field, default in required_fields.items():
                if field not in review_dict:
                    review_dict[field] = default
            
            # Return formatted JSON
            return json.dumps(review_dict, indent=2)
            
        except (json.JSONDecodeError, Exception) as e:
            print(f"Error formatting review: {e}")
            # Return the raw text if JSON parsing fails
            return review_text
    
    def review_paper(self, paper_text: str) -> str:
        """
        Synchronous wrapper for paper review
        
        Args:
            paper_text: The full text of the research paper
            
        Returns:
            A comprehensive review of the paper
        """
        try:
            # Run the async review in an event loop
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(self.review_paper_async(paper_text))
            finally:
                loop.close()
                
        except Exception as e:
            return f"Error in review: {str(e)}"
    
    def set_model(self, model_name: str):
        """Update the language model"""
        self.model_name = model_name
        dspy.configure(lm=dspy.LM(model_name))


# Example usage
async def example_usage():
    """Example of how to use the ReviewAgent"""
    
    # Initialize agent (will load API keys from .env)
    agent = ReviewAgent()
    
    # Sample paper text
    sample_paper = """
    Title: Attention Is All You Need
    
    Abstract: The dominant sequence transduction models are based on complex recurrent 
    or convolutional neural networks that include an encoder and a decoder. The best 
    performing models also connect the encoder and decoder through an attention mechanism. 
    We propose a new simple network architecture, the Transformer, based solely on 
    attention mechanisms, dispensing with recurrence and convolutions entirely.
    Experiments on two machine translation tasks show these models to be superior in quality 
    while being more parallelizable and requiring significantly less time to train.
    
    Introduction: Recurrent neural networks, long short-term memory and gated recurrent 
    neural networks in particular, have been firmly established as state of the art 
    approaches in sequence modeling and transduction problems such as language modeling 
    and machine translation. Numerous efforts have since continued to push the boundaries 
    of recurrent language models and encoder-decoder architectures.
    
    Methods: Our model architecture is based on the encoder-decoder structure commonly 
    used in neural machine translation. We replace the recurrent layers with multi-headed 
    self-attention and position-wise fully connected layers for both the encoder and decoder.
    
    Results: On the WMT 2014 English-to-German translation task, our model achieves a BLEU 
    score of 28.4, improving over the existing best results by over 2 BLEU. On the 
    WMT 2014 English-to-French translation task, our model establishes a new 
    state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs.
    
    Conclusion: We presented the Transformer, the first sequence transduction model based 
    entirely on attention, replacing recurrent layers most commonly used in encoder-decoder 
    architectures with multi-headed self-attention. The Transformer can be trained 
    significantly faster than architectures based on recurrent or convolutional layers.
    """
    
    print("Reviewing paper...")
    review = await agent.review_paper_async(sample_paper)
    print("\n=== Paper Review ===")
    print(review)
    
    return review


if __name__ == "__main__":
    # Run the example
    asyncio.run(example_usage())
