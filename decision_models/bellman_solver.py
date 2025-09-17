"""
Bellman equation solver for dynamic programming approach.
Implements the rational decision-making model using dynamic programming.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import REWARD_WORK, COST_IF_INFECTED, DISCOUNT_FACTOR, NUM_ROUNDS
from environment import utility_work, utility_stay


def bellman_value_iteration(infection_prob: float, 
                           num_rounds: int = NUM_ROUNDS,
                           reward: float = None,
                           cost: float = None) -> tuple:
    """
    Solve the decision problem using Bellman equation with value iteration.
    
    Args:
        infection_prob: Probability of infection when working
        num_rounds: Number of decision rounds
        reward: Reward for working (defaults to REWARD_WORK from config)
        cost: Cost if infected (defaults to COST_IF_INFECTED from config)
        
    Returns:
        Tuple of (optimal_policy, value_function)
    """
    # Use config defaults if not specified
    if reward is None:
        reward = REWARD_WORK
    if cost is None:
        cost = COST_IF_INFECTED
    
    # Initialize value function for the final period
    # V[t][state] where state: 0=healthy, 1=infected
    V = [{} for _ in range(num_rounds + 1)]
    policy = [{} for _ in range(num_rounds)]
    
    # Terminal values (no more decisions to make)
    V[num_rounds][0] = 0  # Healthy at end
    V[num_rounds][1] = 0  # Infected at end (already paid cost)
    
    # Backward induction
    for t in range(num_rounds - 1, -1, -1):
        for state in [0, 1]:  # 0: healthy, 1: infected
            if state == 1:  # Already infected
                # If already infected, working has no additional infection risk
                value_work = reward + DISCOUNT_FACTOR * V[t + 1][1]
                value_stay = 0 + DISCOUNT_FACTOR * V[t + 1][1]
                
                if value_work >= value_stay:
                    policy[t][state] = 1  # Work
                    V[t][state] = value_work
                else:
                    policy[t][state] = 0  # Stay
                    V[t][state] = value_stay
            else:  # Currently healthy
                # Working: get reward but risk infection
                value_work = (1 - infection_prob) * (reward + DISCOUNT_FACTOR * V[t + 1][0]) + \
                           infection_prob * (reward - cost + DISCOUNT_FACTOR * V[t + 1][1])
                
                # Staying: no reward, no risk
                value_stay = 0 + DISCOUNT_FACTOR * V[t + 1][0]
                
                if value_work >= value_stay:
                    policy[t][state] = 1  # Work
                    V[t][state] = value_work
                else:
                    policy[t][state] = 0  # Stay
                    V[t][state] = value_stay
    
    return policy, V


def decide(infection_prob: float) -> float:
    """
    Make decision based on TRUE Bellman equation solution using dynamic programming.
    
    Args:
        infection_prob: Probability of infection when working
        
    Returns:
        Probability of choosing to work (continuous value between 0 and 1)
    """
    # 使用真正的多期Bellman方程求解
    policy, V = bellman_value_iteration(infection_prob)
    
    # 重新计算第一期健康状态下的value差异
    num_rounds = len(V) - 1
    reward = REWARD_WORK
    cost = COST_IF_INFECTED
    
    # 计算work和stay的value
    value_work = (1 - infection_prob) * (reward + DISCOUNT_FACTOR * V[1][0]) + \
                infection_prob * (reward - cost + DISCOUNT_FACTOR * V[1][1])
    value_stay = 0 + DISCOUNT_FACTOR * V[1][0]
    
    # 使用sigmoid函数将value差异转换为概率
    # 温度参数控制概率的陡峭程度，值越大越接近deterministic
    temperature = 10.0
    value_diff = value_work - value_stay
    
    import math
    prob_work = 1 / (1 + math.exp(-temperature * value_diff / 100))  # 除以100进行数值稳定
    
    return float(prob_work)


def decide_single_period(infection_prob: float) -> float:
    """
    Make decision based on SINGLE-PERIOD expected utility (for comparison).
    This is NOT Bellman equation - it's myopic decision making.
    
    Args:
        infection_prob: Probability of infection when working
        
    Returns:
        Probability of choosing to work (continuous value between 0 and 1)
    """
    # 单期期望效用计算（短视决策）
    eu_work = utility_work(infection_prob)
    eu_stay = utility_stay()
    
    # 使用sigmoid函数将效用差异转换为概率
    temperature = 10.0
    utility_diff = eu_work - eu_stay
    
    import math
    prob_work = 1 / (1 + math.exp(-temperature * utility_diff / 100))  # 除以100进行数值稳定
    
    return float(prob_work)


def get_decision_threshold() -> float:
    """
    Calculate the infection probability threshold where agent is indifferent.
    
    Returns:
        Threshold probability
    """
    # At threshold: utility_work(p) = utility_stay()
    # REWARD_WORK - COST_IF_INFECTED * p = 0
    # p = REWARD_WORK / COST_IF_INFECTED
    return REWARD_WORK / COST_IF_INFECTED


if __name__ == "__main__":
    # Test the model
    test_probs = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
    print("🔍 BELLMAN SOLVER COMPARISON TEST:")
    print(f"Decision threshold (single-period): {get_decision_threshold():.3f}")
    print("=" * 60)
    
    print(f"{'Infection Prob':<15} {'Multi-Period':<15} {'Single-Period':<15} {'Difference':<10}")
    print("-" * 60)
    
    differences = []
    for p in test_probs:
        # 真正的多期Bellman决策
        multi_decision = decide(p)
        
        # 单期短视决策
        single_decision = decide_single_period(p)
        
        # 计算差异
        diff = multi_decision - single_decision
        differences.append(abs(diff))
        
        print(f"{p:<15.3f} {multi_decision:<15.1f} {single_decision:<15.1f} {diff:<10.3f}")
    
    avg_difference = sum(differences) / len(differences)
    max_difference = max(differences)
    
    print("=" * 60)
    print(f"📊 SUMMARY:")
    print(f"Average absolute difference: {avg_difference:.3f}")
    print(f"Maximum absolute difference: {max_difference:.3f}")
    
    if max_difference > 0.1:
        print("✅ SUCCESS: Significant forward-looking behavior detected!")
        print("   Multi-period Bellman differs from single-period myopic decisions.")
    else:
        print("❌ PROBLEM: No significant difference between multi and single period.")
        print("   Need to adjust parameters or scenario design.")
    
    print(f"\n🔬 BELLMAN VALUE ITERATION EXAMPLE (p=0.1):")
    policy, V = bellman_value_iteration(0.1)
    print(f"Value function V[0][0] (healthy, period 0): {V[0][0]:.3f}")
    print(f"Value function V[0][1] (infected, period 0): {V[0][1]:.3f}")
    print(f"Optimal policy π[0][0] (healthy, period 0): {policy[0][0]}")
    print(f"Optimal policy π[0][1] (infected, period 0): {policy[0][1]}") 