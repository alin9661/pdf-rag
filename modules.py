"""DSPy Signatures and Predictors for RAG and extraction."""
import dspy


class RAGSig(dspy.Signature):
    """Answer the question using ONLY the provided context; include citations."""
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()
    citations: list[str] = dspy.OutputField()


class ExtractSig(dspy.Signature):
    """Return STRICT JSON per schema_hint using ONLY the provided context."""
    context: str = dspy.InputField()
    schema_hint: str = dspy.InputField()
    extraction: dict = dspy.OutputField()


class FactJudgeSig(dspy.Signature):
    """Is the answer fully supported by context?"""
    context: str = dspy.InputField()
    answer: str = dspy.InputField()
    factually_correct: bool = dspy.OutputField()


# Predictor instances
Answerer = dspy.Predict(RAGSig)
Extractor = dspy.Predict(ExtractSig)
Judge = dspy.ChainOfThought(FactJudgeSig)