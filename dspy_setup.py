"""DSPy configuration and setup."""
import dspy
from config import DEFAULT_LM, OPENAI_API_KEY
import os

# Ensure API key is set
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not set in environment")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# Configure DSPy with default language model
lm = dspy.LM(DEFAULT_LM)
dspy.configure(lm=lm)


def get_lm(model: str | None = None) -> dspy.LM:
    """
    Get a language model instance.
    
    Args:
        model: Optional model string (e.g., "openai/gpt-4o-mini")
               If None, returns the default configured LM
               
    Returns:
        DSPy LM instance
    """
    if model:
        return dspy.LM(model)
    return lm