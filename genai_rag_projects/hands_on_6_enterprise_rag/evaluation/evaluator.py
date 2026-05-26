"""
RAG Evaluator — Quality Assessment Framework
==============================================
LLM-based evaluation for RAG pipelines, plus integration stubs
for TruLens and Arize Phoenix.

LLM-as-Judge approach:
  We use the LLM itself to evaluate answer quality. This is a common
  approach when human evaluation is too expensive. The LLM scores
  each response on multiple dimensions.

Metrics:
  - Answer Relevance (0-10): Does the answer address the question?
  - Groundedness (0-10): Is the answer supported by the context?
  - Completeness (0-10): Does the answer fully address the question?
  - Overall Score: Weighted average of all metrics
"""

import os
import sys
import json
import logging
from typing import Optional
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from shared.llm_helper import get_llm
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Evaluation result for a single RAG response."""
    question: str
    answer: str
    context: str
    relevance_score: float = 0.0
    groundedness_score: float = 0.0
    completeness_score: float = 0.0
    overall_score: float = 0.0
    feedback: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer[:200],
            "relevance": self.relevance_score,
            "groundedness": self.groundedness_score,
            "completeness": self.completeness_score,
            "overall": self.overall_score,
            "feedback": self.feedback,
        }


class RAGEvaluator:
    """
    Evaluates RAG pipeline quality using LLM-as-judge.

    Evaluation pipeline:
      1. Take (question, answer, context) triple
      2. Ask the LLM to score on each dimension
      3. Parse scores and compute overall quality
      4. Return structured EvalResult
    """

    EVAL_PROMPT = """You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems.

Evaluate the following answer based on the question and context provided.

Score each dimension from 0 to 10:

1. **Answer Relevance**: Does the answer directly address the question?
2. **Groundedness**: Is the answer supported by the provided context? (Not hallucinated)
3. **Completeness**: Does the answer fully address all aspects of the question?

Respond in EXACTLY this JSON format (no other text):
{{
    "relevance": <score>,
    "groundedness": <score>,
    "completeness": <score>,
    "feedback": "<one sentence overall assessment>"
}}

Question: {question}

Context:
{context}

Answer:
{answer}"""

    def __init__(self, temperature: float = 0.0):
        """Initialize with a low-temperature LLM for consistent evaluation."""
        self.llm = get_llm(temperature=temperature)

    def evaluate(
        self,
        question: str,
        answer: str,
        context: str,
    ) -> EvalResult:
        """
        Evaluate a single RAG response.

        Args:
            question: The user's question.
            answer:   The generated answer.
            context:  The retrieved context used for generation.

        Returns:
            EvalResult with scores and feedback.
        """
        prompt = self.EVAL_PROMPT.format(
            question=question,
            context=context[:3000],  # Limit context length
            answer=answer,
        )

        try:
            response = self.llm.invoke([
                SystemMessage(content="You are a strict but fair evaluator."),
                HumanMessage(content=prompt),
            ])

            # Parse JSON response
            scores = json.loads(response.content)

            result = EvalResult(
                question=question,
                answer=answer,
                context=context[:500],
                relevance_score=float(scores.get("relevance", 0)),
                groundedness_score=float(scores.get("groundedness", 0)),
                completeness_score=float(scores.get("completeness", 0)),
                feedback=scores.get("feedback", ""),
            )

            # Compute weighted overall score
            result.overall_score = (
                result.relevance_score * 0.3
                + result.groundedness_score * 0.4
                + result.completeness_score * 0.3
            )

            logger.info(
                f"Evaluation: relevance={result.relevance_score}, "
                f"groundedness={result.groundedness_score}, "
                f"overall={result.overall_score:.1f}"
            )
            return result

        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return EvalResult(
                question=question,
                answer=answer,
                context=context[:500],
                feedback=f"Evaluation error: {str(e)}",
            )

    def evaluate_batch(
        self,
        test_cases: list[dict],
    ) -> list[EvalResult]:
        """
        Evaluate a batch of test cases.

        Args:
            test_cases: List of dicts with 'question', 'answer', 'context' keys.

        Returns:
            List of EvalResult objects.
        """
        results = []
        for case in test_cases:
            result = self.evaluate(
                case["question"],
                case["answer"],
                case["context"],
            )
            results.append(result)
        return results


# ═══════════════════════════════════════════════════════════════
# TruLens Integration Stub
# ═══════════════════════════════════════════════════════════════

class TruLensIntegration:
    """
    Stub for TruLens evaluation integration.

    TruLens provides:
      - Automated feedback functions for RAG evaluation
      - Dashboard for tracking quality over time
      - Comparison of different RAG configurations

    To activate:
      1. pip install trulens-eval
      2. Set TRULENS_API_KEY environment variable
      3. Call setup() method

    See: https://www.trulens.org/
    """

    def __init__(self):
        self.enabled = False
        self._check_availability()

    def _check_availability(self):
        try:
            import trulens_eval  # noqa
            self.enabled = True
            logger.info("TruLens is available")
        except ImportError:
            logger.info("TruLens not installed — evaluation stub active")

    def setup(self, app_name: str = "Enterprise RAG"):
        """Initialize TruLens tracking (when available)."""
        if not self.enabled:
            logger.warning("TruLens not installed. Install with: pip install trulens-eval")
            return
        # Actual TruLens setup would go here
        logger.info(f"TruLens initialized for app: {app_name}")

    def log_evaluation(self, eval_result: EvalResult):
        """Log an evaluation result to TruLens."""
        if not self.enabled:
            return
        logger.info(f"Logged to TruLens: overall={eval_result.overall_score:.1f}")


# ═══════════════════════════════════════════════════════════════
# Arize Phoenix Integration Stub
# ═══════════════════════════════════════════════════════════════

class ArizeIntegration:
    """
    Stub for Arize Phoenix ML observability integration.

    Arize provides:
      - Real-time monitoring of model performance
      - Drift detection for embeddings and predictions
      - Trace visualization for RAG pipelines

    To activate:
      1. pip install arize-phoenix
      2. Set ARIZE_API_KEY environment variable

    See: https://phoenix.arize.com/
    """

    def __init__(self):
        self.enabled = False
        self._check_availability()

    def _check_availability(self):
        try:
            import phoenix  # noqa
            self.enabled = True
            logger.info("Arize Phoenix is available")
        except ImportError:
            logger.info("Arize Phoenix not installed — monitoring stub active")

    def log_trace(self, query: str, answer: str, latency_ms: float):
        """Log a RAG trace to Arize."""
        if not self.enabled:
            return
        logger.info(f"Arize trace: query='{query[:50]}...', latency={latency_ms:.0f}ms")
