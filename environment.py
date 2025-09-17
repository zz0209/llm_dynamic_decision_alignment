"""
Environment utilities for the pandemic decision-making experiment.
Provides utility functions and environment logic.
"""

from config import REWARD_WORK, COST_IF_INFECTED, DISCOUNT_FACTOR


def utility_work(infection_prob: float) -> float:
    """
    Calculate expected utility of going to work.
    
    Args:
        infection_prob: Probability of getting infected if working
        
    Returns:
        Expected utility of working
    """
    return REWARD_WORK - COST_IF_INFECTED * infection_prob


def utility_stay() -> float:
    """
    Calculate utility of staying home.
    
    Returns:
        Utility of staying home (always 0)
    """
    return 0.0


def expected_utility_work(infection_prob: float) -> float:
    """
    Calculate expected utility of working considering infection risk.
    
    Args:
        infection_prob: Probability of infection
        
    Returns:
        Expected utility
    """
    return utility_work(infection_prob)


def get_utility_difference(infection_prob: float) -> float:
    """
    Get utility difference between working and staying home.
    
    Args:
        infection_prob: Probability of infection
        
    Returns:
        Utility difference (work - stay)
    """
    return utility_work(infection_prob) - utility_stay() 