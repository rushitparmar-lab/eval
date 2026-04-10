"""Real LLM judge implementations using multiple providers."""

import json
import re
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

from .base_judge import BaseJudge, JudgeResult


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate response from LLM."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI provider implementation."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        """Initialize OpenAI provider."""
        try:
            import openai
            self.client = openai.OpenAI(api_key=api_key)
            self.model = model
        except ImportError:
            raise ImportError("OpenAI package not installed. Run: pip install openai")

    def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate response using OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 500)
        )
        return response.choices[0].message.content


class AnthropicProvider(LLMProvider):
    """Anthropic provider implementation."""

    def __init__(self, api_key: str, model: str = "claude-3-haiku-20240307"):
        """Initialize Anthropic provider."""
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
            self.model = model
        except ImportError:
            raise ImportError("Anthropic package not installed. Run: pip install anthropic")

    def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate response using Anthropic API."""
        # Convert messages format for Anthropic
        system_message = None
        user_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
            else:
                user_messages.append(msg)

        response = self.client.messages.create(
            model=self.model,
            system=system_message,
            messages=user_messages,
            temperature=kwargs.get("temperature", 0.1),
            max_tokens=kwargs.get("max_tokens", 500)
        )
        return response.content[0].text


class GoogleProvider(LLMProvider):
    """Google Gemini provider implementation."""

    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        """Initialize Google provider."""
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model)
        except ImportError:
            raise ImportError("Google AI package not installed. Run: pip install google-generativeai")

    def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate response using Google Gemini API."""
        # Convert messages to Gemini format
        conversation = []
        for msg in messages:
            if msg["role"] == "system":
                conversation.append(f"System: {msg['content']}")
            elif msg["role"] == "user":
                conversation.append(f"Human: {msg['content']}")

        prompt = "\n\n".join(conversation)
        response = self.model.generate_content(prompt)
        return response.text


class LLMJudge(BaseJudge):
    """LLM-based judge for evaluating correctness and quality."""

    def __init__(self, provider: LLMProvider):
        """
        Initialize LLM judge with provider.

        Args:
            provider: LLM provider instance
        """
        self.provider = provider

    def evaluate_correctness(
        self,
        user_query: str,
        expected_tools: List[str],
        actual_tools: List[str],
        agent_output: str
    ) -> JudgeResult:
        """
        Evaluate correctness of tool selection using LLM.

        Considers:
        - Missing essential tools (inferred from context)
        - Extra repetitive/useless tools
        - Tool order (wrong order reduces score by 1-2 points)
        """
        prompt_messages = [
            {
                "role": "system",
                "content": """You are an expert judge evaluating tool selection correctness for an orchestrator agent.

Evaluate based on these criteria:
1. Missing essential tools: Penalize if critical tools for the query were missed
2. Extra repetitive tools: Penalize duplicate tools with same parameters
3. Extra useless tools: Penalize tools that don't advance toward the goal or whose output wasn't used
4. Tool order: Wrong order reduces score by 1-2 points moderately

Return ONLY a JSON response with this format:
{"score": 8.5, "explanation": "Missing search tool (-1), good overall selection (+1)"}

Score range: 0-10 (10 = perfect tool selection)"""
            },
            {
                "role": "user",
                "content": f"""User Query: {user_query}

Expected Tools (reference): {json.dumps(expected_tools)}
Actual Tools Used: {json.dumps(actual_tools)}

Agent Output: {agent_output}

Evaluate the tool selection correctness:"""
            }
        ]

        response = self.provider.generate_response(prompt_messages)
        return self._parse_judge_response(response)

    def evaluate_quality(
        self,
        user_query: str,
        agent_output: str
    ) -> JudgeResult:
        """
        Evaluate quality of the final output using LLM.

        Focuses on formatting, completeness, and response quality.
        """
        prompt_messages = [
            {
                "role": "system",
                "content": """You are an expert judge evaluating the quality of an agent's output.

Evaluate based on these criteria:
1. Formatting: Is the data well-formatted and easy to read?
2. Completeness: Does it fully address the user's query?
3. Clarity: Is the response clear and understandable?
4. Usefulness: Does it provide actionable or valuable information?

Return ONLY a JSON response with this format:
{"score": 7.5, "explanation": "Well formatted but missing some details (-1.5)"}

Score range: 0-10 (10 = perfect output quality)"""
            },
            {
                "role": "user",
                "content": f"""User Query: {user_query}

Agent Output: {agent_output}

Evaluate the output quality:"""
            }
        ]

        response = self.provider.generate_response(prompt_messages)
        return self._parse_judge_response(response)

    def _parse_judge_response(self, response: str) -> JudgeResult:
        """
        Parse LLM response to extract score and explanation.

        Args:
            response: Raw LLM response

        Returns:
            JudgeResult with parsed score and explanation
        """
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{[^}]+\}', response)
            if json_match:
                data = json.loads(json_match.group())
                score = float(data.get("score", 0))
                explanation = data.get("explanation", "No explanation provided")

                # Ensure score is in valid range
                score = max(0.0, min(10.0, score))
                return JudgeResult(score=score, explanation=explanation)

        except (json.JSONDecodeError, ValueError, KeyError):
            pass

        # Fallback: try to extract numeric score from response
        score_match = re.search(r'(\d+\.?\d*)', response)
        if score_match:
            score = float(score_match.group(1))
            score = max(0.0, min(10.0, score))
            explanation = "Parsed from response: " + response[:100]
            return JudgeResult(score=score, explanation=explanation)

        # Final fallback
        return JudgeResult(score=5.0, explanation="Failed to parse LLM response")


# Factory function for easy judge creation
def create_llm_judge(provider_type: str, api_key: str, model: Optional[str] = None) -> LLMJudge:
    """
    Create LLM judge with specified provider.

    Args:
        provider_type: "openai", "anthropic", or "google"
        api_key: API key for the provider
        model: Optional model name (uses defaults if not specified)

    Returns:
        Configured LLMJudge instance
    """
    provider_map = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "google": GoogleProvider
    }

    if provider_type not in provider_map:
        raise ValueError(f"Unknown provider: {provider_type}. Supported: {list(provider_map.keys())}")

    provider_class = provider_map[provider_type]
    if model:
        provider = provider_class(api_key, model)
    else:
        provider = provider_class(api_key)

    return LLMJudge(provider)