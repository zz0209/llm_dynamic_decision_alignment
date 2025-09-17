"""
Logistic model for decision-making using sigmoid function.
Simulates bounded rational behavior with smooth probability transitions.
"""

import math
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import LOGISTIC_K, LOGISTIC_X0


def sigmoid(x: float, k: float = LOGISTIC_K, x0: float = LOGISTIC_X0) -> float:
    """
    Sigmoid function for smooth probability transitions.
    
    Args:
        x: Input value (infection probability)
        k: Steepness parameter (higher = steeper transition)
        x0: Midpoint parameter (infection prob where decision prob = 0.5)
        
    Returns:
        Probability value between 0 and 1
    """
    try:
        return 1 / (1 + math.exp(k * (x - x0)))
    except OverflowError:
        # Handle extreme values
        return 0.0 if x > x0 else 1.0


def decide(infection_prob: float) -> float:
    """
    Make decision based on logistic model.
    
    Args:
        infection_prob: Probability of infection when working
        
    Returns:
        Probability of choosing to work
    """
    # Use sigmoid function: higher infection prob -> lower work prob
    work_prob = sigmoid(infection_prob, LOGISTIC_K, LOGISTIC_X0)
    return work_prob


def get_model_parameters() -> dict:
    """
    Get current model parameters.
    
    Returns:
        Dictionary of model parameters
    """
    return {
        'k': LOGISTIC_K,
        'x0': LOGISTIC_X0,
        'description': f'Logistic model with k={LOGISTIC_K}, x0={LOGISTIC_X0}'
    }


def set_parameters(k: float = None, x0: float = None) -> None:
    """
    Set model parameters (for experimentation).
    
    Args:
        k: Steepness parameter
        x0: Midpoint parameter
    """
    global LOGISTIC_K, LOGISTIC_X0
    if k is not None:
        LOGISTIC_K = k
    if x0 is not None:
        LOGISTIC_X0 = x0


def get_decision_curve(infection_probs: list) -> list:
    """
    Generate decision curve for a range of infection probabilities.
    
    Args:
        infection_probs: List of infection probabilities
        
    Returns:
        List of corresponding work probabilities
    """
    return [decide(p) for p in infection_probs]


if __name__ == "__main__":
    # Test the model
    test_probs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    print("Logistic Model Test:")
    print(f"Parameters: k={LOGISTIC_K}, x0={LOGISTIC_X0}")
    for p in test_probs:
        work_prob = decide(p)
        print(f"p={p:.1f}: work_prob={work_prob:.3f}") 