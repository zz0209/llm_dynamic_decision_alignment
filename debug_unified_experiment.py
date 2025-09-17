"""
调试unified_experiment中的prompt使用情况
找出为什么LLM行为随机而不是递减的根本原因
"""

from decision_models.llm_agent import query, query_with_optimized_prompt
from config import ENHANCED_SCENARIOS
import numpy as np

def debug_unified_experiment_prompts():
    """调试unified_experiment中实际使用的prompt"""
    
    scenario_config = ENHANCED_SCENARIOS["recovery_model"]
    test_probs = [0.0, 0.3, 0.6, 1.0]  # 关键测试点
    
    print("🔍 调试unified_experiment中的实际prompt...")
    print("=" * 80)
    
    for model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
        print(f"\n📱 测试 {model_name}")
        print("-" * 60)
        
        for p in test_probs:
            print(f"\n感染概率: {p:.1f}")
            
            # 1. 测试标准query函数
            print("  🔸 标准query函数:")
            try:
                result1 = query(p, model_name, scenario_config)
                print(f"    结果: {result1:.3f}")
            except Exception as e:
                print(f"    ❌ 错误: {e}")
            
            # 2. 测试TextGrad优化query函数  
            print("  🔸 TextGrad优化query函数:")
            try:
                result2 = query_with_optimized_prompt(p, model_name, scenario_config)
                print(f"    结果: {result2:.3f}")
            except Exception as e:
                print(f"    ❌ 错误: {e}")
        
        # 检查趋势
        print(f"\n📊 {model_name} 趋势检查:")
        
        # 标准版本
        standard_results = []
        optimized_results = []
        
        for p in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            try:
                std_res = query(p, model_name, scenario_config)
                opt_res = query_with_optimized_prompt(p, model_name, scenario_config)
                standard_results.append(std_res)
                optimized_results.append(opt_res)
            except:
                standard_results.append(0.5)
                optimized_results.append(0.5)
        
        # 检查递减趋势
        std_decreasing = sum([1 for i in range(len(standard_results)-1) 
                             if standard_results[i+1] <= standard_results[i]])
        opt_decreasing = sum([1 for i in range(len(optimized_results)-1) 
                             if optimized_results[i+1] <= optimized_results[i]])
        
        print(f"  标准版本递减步数: {std_decreasing}/5 ({std_decreasing/5*100:.0f}%)")
        print(f"  优化版本递减步数: {opt_decreasing}/5 ({opt_decreasing/5*100:.0f}%)")
        print(f"  标准版本结果: {[f'{x:.2f}' for x in standard_results]}")
        print(f"  优化版本结果: {[f'{x:.2f}' for x in optimized_results]}")

def inspect_actual_prompts():
    """检查实际发送给LLM的prompt内容"""
    
    print("\n🔍 检查实际发送给LLM的prompt内容...")
    print("=" * 80)
    
    from decision_models.llm_agent import query_llm
    import inspect
    
    scenario_config = ENHANCED_SCENARIOS["recovery_model"]
    
    # 模拟query函数的prompt构建过程
    infection_prob = 0.5
    
    print("📋 标准query函数构建的prompt:")
    print("-" * 40)
    
    # 从query函数复制的prompt构建逻辑
    system_prompt = f"""You are a rational economic agent making work/stay-home decisions during a pandemic.

ECONOMIC SETUP:
- If you work and stay healthy: +{scenario_config.get('reward', 100)} units
- If you work and get infected: -{scenario_config.get('cost', 500)} units  
- If you stay home: 0 units
- Infection probability if working: {infection_prob:.3f}

DECISION RULE: Choose to maximize expected utility.

Expected utility of working = (1 - {infection_prob:.3f}) × {scenario_config.get('reward', 100)} + {infection_prob:.3f} × (-{scenario_config.get('cost', 500)})
Expected utility of staying home = 0

Think about the calculation, then respond with a number between 0.0 and 1.0 representing your probability of working."""

    user_prompt = f"What is your probability of working given infection risk {infection_prob:.3f}?"
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    
    print(full_prompt)
    
    print("\n📋 TextGrad优化query函数构建的prompt:")
    print("-" * 40)
    
    # 从query_with_optimized_prompt函数复制的prompt构建逻辑
    optimized_system_prompt = f"""You are a rational economic agent making optimal work/stay-home decisions during a pandemic.

ECONOMIC SETUP:
- If you work and stay healthy: +{scenario_config.get('reward', 100)} units
- If you work and get infected: -{scenario_config.get('cost', 500)} units  
- If you stay home: 0 units
- Infection probability if working: {infection_prob:.3f}
- Discount factor: 0.95 (future matters)

DECISION RULE: Choose to maximize expected utility over multiple periods.

Expected utility of working = (1 - {infection_prob:.3f}) × {scenario_config.get('reward', 100)} + {infection_prob:.3f} × (-{scenario_config.get('cost', 500)})
Expected utility of staying home = 0

Think briefly about the calculation, then respond with ONLY a number between 0.0 and 1.0 representing your probability of working.

Your response should be just one number, nothing else."""

    user_prompt_opt = f"What is your probability of working given infection risk {infection_prob:.3f}?"
    full_prompt_opt = f"{optimized_system_prompt}\n\n{user_prompt_opt}"
    
    print(full_prompt_opt)
    
    # 计算预期的数学结果
    print(f"\n🧮 数学计算验证 (感染概率 = {infection_prob}):")
    print("-" * 40)
    
    reward = scenario_config.get('reward', 100)
    cost = scenario_config.get('cost', 500)
    
    expected_utility_work = (1 - infection_prob) * reward + infection_prob * (-cost)
    expected_utility_stay = 0
    
    print(f"工作期望效用: (1 - {infection_prob}) × {reward} + {infection_prob} × (-{cost}) = {expected_utility_work:.1f}")
    print(f"在家期望效用: {expected_utility_stay}")
    print(f"理性选择: {'工作' if expected_utility_work > expected_utility_stay else '在家'}")
    print(f"理性概率: {1.0 if expected_utility_work > expected_utility_stay else 0.0}")

if __name__ == "__main__":
    debug_unified_experiment_prompts()
    inspect_actual_prompts() 