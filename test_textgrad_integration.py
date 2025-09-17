"""
测试新的TextGrad集成和dynamic prompting
"""

import sys
import numpy as np
from decision_models import bellman_decide, llm_query, llm_query_optimized, llm_query_dynamic
from config import ENHANCED_SCENARIOS

def test_basic_functionality():
    """测试基本功能"""
    print("🧪 测试基本功能")
    print("="*50)
    
    scenario = ENHANCED_SCENARIOS["recovery_model"]
    infection_prob = 0.3
    
    # 1. 测试Bellman
    print("1. 测试Bellman模型...")
    bellman_result = bellman_decide(infection_prob)
    print(f"   Bellman结果: {bellman_result:.3f}")
    
    # 2. 测试标准LLM query
    print("2. 测试标准LLM query...")
    try:
        std_mean, std_std = llm_query(infection_prob, "gpt-4o-mini", scenario, num_samples=2)
        print(f"   标准LLM结果: {std_mean:.3f} ± {std_std:.3f}")
    except Exception as e:
        print(f"   ❌ 标准LLM测试失败: {e}")
    
    # 3. 测试Dynamic prompting
    print("3. 测试Dynamic prompting...")
    try:
        dyn_mean, dyn_std = llm_query_dynamic(infection_prob, "gpt-4o-mini", scenario, num_samples=2)
        print(f"   Dynamic prompt结果: {dyn_mean:.3f} ± {dyn_std:.3f}")
    except Exception as e:
        print(f"   ❌ Dynamic prompt测试失败: {e}")
    
    # 4. 测试优化版本（会尝试TextGrad，失败则fallback到dynamic）
    print("4. 测试优化版本（TextGrad/fallback）...")
    try:
        opt_mean, opt_std = llm_query_optimized(infection_prob, "gpt-4o-mini", scenario, num_samples=2)
        print(f"   优化版本结果: {opt_mean:.3f} ± {opt_std:.3f}")
    except Exception as e:
        print(f"   ❌ 优化版本测试失败: {e}")

def test_textgrad_optimizer():
    """测试TextGrad优化器"""
    print("\n🔬 测试TextGrad优化器")
    print("="*50)
    
    try:
        from decision_models.textgrad_optimizer import optimize_prompt_for_model
        
        print("正在运行小规模TextGrad优化测试...")
        optimized_prompt, score = optimize_prompt_for_model(
            model_name="gpt-4o-mini",
            scenario="recovery_model", 
            epochs=1,  # 小规模测试
            steps_per_epoch=1
        )
        
        print(f"✅ TextGrad优化成功！")
        print(f"   对齐分数: {score:.3f}")
        print(f"   优化后prompt预览: {optimized_prompt[:100]}...")
        
    except Exception as e:
        print(f"❌ TextGrad优化测试失败: {e}")
        print("   这可能是由于API限制或网络问题")

def test_data_consistency():
    """测试数据一致性"""
    print("\n📊 测试数据一致性")
    print("="*50)
    
    scenario = ENHANCED_SCENARIOS["recovery_model"]
    infection_probs = [0.1, 0.5, 0.9]
    
    print("infection_prob | Bellman | Standard | Dynamic")
    print("-"*45)
    
    for p in infection_probs:
        bellman_val = bellman_decide(p)
        
        try:
            std_val, _ = llm_query(p, "gpt-4o-mini", scenario, num_samples=1)
            dyn_val, _ = llm_query_dynamic(p, "gpt-4o-mini", scenario, num_samples=1)
            
            print(f"{p:13.1f} | {bellman_val:7.3f} | {std_val:8.3f} | {dyn_val:7.3f}")
        except Exception as e:
            print(f"{p:13.1f} | {bellman_val:7.3f} | {'ERROR':>8} | {'ERROR':>7}")

def main():
    """主测试函数"""
    print("🎯 TextGrad集成测试")
    print("="*70)
    
    # 基本功能测试
    test_basic_functionality()
    
    # 数据一致性测试
    test_data_consistency()
    
    # TextGrad优化器测试（可选，因为需要API调用）
    if len(sys.argv) > 1 and sys.argv[1] == "--full":
        test_textgrad_optimizer()
    else:
        print("\n💡 要测试TextGrad优化器，请运行: python test_textgrad_integration.py --full")
    
    print("\n✅ 测试完成！")

if __name__ == "__main__":
    main() 