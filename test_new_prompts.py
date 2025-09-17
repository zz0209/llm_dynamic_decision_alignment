"""
测试真正修复后的prompt版本
"""

from decision_models.llm_agent import query, query_with_optimized_prompt
from config import ENHANCED_SCENARIOS
import numpy as np

def test_really_fixed_prompts():
    """测试真正修复后的prompt"""
    
    scenario_config = ENHANCED_SCENARIOS["recovery_model"]
    test_probs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    print("🧪 测试真正修复后的prompt...")
    print("=" * 80)
    
    for model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
        print(f"\n📱 测试 {model_name}")
        print("-" * 60)
        
        standard_results = []
        optimized_results = []
        
        for p in test_probs:
            print(f"\n感染概率: {p:.1f}")
            
            # 计算预期的数学结果
            reward = scenario_config.get('reward', 100)
            cost = scenario_config.get('cost', 500)
            expected_utility_work = (1 - p) * reward + p * (-cost)
            expected_rational = 1.0 if expected_utility_work > 0 else 0.0
            
            # 测试标准version
            try:
                std_result = query(p, model_name, scenario_config)
                standard_results.append(std_result)
                print(f"  🔸 标准: {std_result:.3f} (期望: {expected_rational:.3f}, EU: {expected_utility_work:.1f})")
            except Exception as e:
                print(f"  ❌ 标准错误: {e}")
                standard_results.append(0.5)
            
            # 测试优化version
            try:
                opt_result = query_with_optimized_prompt(p, model_name, scenario_config)
                optimized_results.append(opt_result)
                print(f"  🔸 优化: {opt_result:.3f} (期望: {expected_rational:.3f}, EU: {expected_utility_work:.1f})")
            except Exception as e:
                print(f"  ❌ 优化错误: {e}")
                optimized_results.append(0.5)
            
            # 检查是否符合理性预期
            std_correct = abs(std_result - expected_rational) < 0.1
            opt_correct = abs(opt_result - expected_rational) < 0.1
            
            if not std_correct:
                print(f"    ⚠️ 标准版本不理性: 得到{std_result:.3f}, 期望{expected_rational:.3f}")
            if not opt_correct:
                print(f"    ⚠️ 优化版本不理性: 得到{opt_result:.3f}, 期望{expected_rational:.3f}")
        
        # 总体分析
        print(f"\n📊 {model_name} 总体分析:")
        
        # 计算理性率
        rational_count_std = sum([1 for i, p in enumerate(test_probs) 
                                 if abs(standard_results[i] - (1.0 if (1-p)*100 + p*(-500) > 0 else 0.0)) < 0.1])
        rational_count_opt = sum([1 for i, p in enumerate(test_probs) 
                                 if abs(optimized_results[i] - (1.0 if (1-p)*100 + p*(-500) > 0 else 0.0)) < 0.1])
        
        print(f"  标准版本理性率: {rational_count_std}/{len(test_probs)} ({rational_count_std/len(test_probs)*100:.0f}%)")
        print(f"  优化版本理性率: {rational_count_opt}/{len(test_probs)} ({rational_count_opt/len(test_probs)*100:.0f}%)")
        
        print(f"  标准版本结果: {[f'{x:.1f}' for x in standard_results]}")
        print(f"  优化版本结果: {[f'{x:.1f}' for x in optimized_results]}")
        
        # 找到切换点
        cutoff_std = None
        cutoff_opt = None
        
        for i in range(len(test_probs)-1):
            if standard_results[i] > 0.5 and standard_results[i+1] <= 0.5:
                cutoff_std = (test_probs[i] + test_probs[i+1]) / 2
            if optimized_results[i] > 0.5 and optimized_results[i+1] <= 0.5:
                cutoff_opt = (test_probs[i] + test_probs[i+1]) / 2
        
        # 理论切换点：当(1-p)*100 + p*(-500) = 0 时，p = 100/600 = 0.167
        theoretical_cutoff = 100 / (100 + 500)
        
        print(f"  理论切换点: {theoretical_cutoff:.3f}")
        print(f"  标准版本切换点: {cutoff_std if cutoff_std else '未找到'}")
        print(f"  优化版本切换点: {cutoff_opt if cutoff_opt else '未找到'}")

if __name__ == "__main__":
    test_really_fixed_prompts() 