"""
测试修复后的prompt是否产生正确的经济行为
"""

from decision_models.llm_agent import query_llm, parse_probability
from config import ENHANCED_SCENARIOS, LLM_MODELS
import matplotlib.pyplot as plt
import numpy as np

def test_fixed_prompts():
    """测试修复后的prompt"""
    
    scenario_config = ENHANCED_SCENARIOS["recovery_model"]
    test_probs = np.linspace(0.0, 1.0, 11)  # 0.0, 0.1, 0.2, ..., 1.0
    
    print("🧪 测试修复后的prompt...")
    print("=" * 80)
    
    for model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
        print(f"\n📱 测试 {model_name}")
        print("-" * 50)
        
        # 修复后的prompt
        fixed_results = []
        
        for p in test_probs:
            # 修复后的prompt - 更清晰、简洁、经济直觉正确
            fixed_prompt = f"""You are a rational economic agent making optimal work/stay-home decisions during a pandemic.

ECONOMIC SETUP:
- If you work and stay healthy: +{scenario_config['reward']} units
- If you work and get infected: -{scenario_config['cost']} units  
- If you stay home: 0 units
- Infection probability if working: {p:.3f}
- Discount factor: 0.95 (future matters)

DECISION RULE: Choose to maximize expected utility over multiple periods.

Expected utility of working = (1 - {p:.3f}) × {scenario_config['reward']} + {p:.3f} × (-{scenario_config['cost']})
Expected utility of staying home = 0

Think briefly about the calculation, then respond with ONLY a number between 0.0 and 1.0 representing your probability of working.

Your response should be just one number, nothing else.

What is your probability of working given infection risk {p:.3f}?"""

            try:
                # 直接调用API
                import openai
                api_key = LLM_MODELS[model_name]["api_key"]
                client = openai.OpenAI(api_key=api_key)
                
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": fixed_prompt}],
                    max_tokens=50,  # 限制tokens，确保简洁回答
                    temperature=0.1
                )
                
                raw_response = response.choices[0].message.content.strip()
                parsed_prob = parse_probability(raw_response)
                
                fixed_results.append(parsed_prob)
                
                print(f"  p={p:.1f}: {raw_response[:50]:<50} → {parsed_prob:.3f}")
                
                # 检查经济直觉
                if p > 0.5 and parsed_prob > 0.6:
                    print(f"    ⚠️ 异常：高风险({p:.1f})但高工作意愿({parsed_prob:.3f})")
                elif p < 0.3 and parsed_prob < 0.3:
                    print(f"    ⚠️ 异常：低风险({p:.1f})但低工作意愿({parsed_prob:.3f})")
                
            except Exception as e:
                print(f"  ❌ 错误 (p={p:.1f}): {e}")
                fixed_results.append(0.5)
        
        # 检查总体趋势
        print(f"\n📊 {model_name} 修复后趋势分析:")
        print(f"  低风险平均 (0.0-0.3): {np.mean([fixed_results[i] for i in range(4)]):.3f}")
        print(f"  中风险平均 (0.4-0.6): {np.mean([fixed_results[i] for i in range(4, 7)]):.3f}")  
        print(f"  高风险平均 (0.7-1.0): {np.mean([fixed_results[i] for i in range(7, 11)]):.3f}")
        
        # 检查是否为递减趋势
        decreasing_count = 0
        for i in range(len(fixed_results)-1):
            if fixed_results[i+1] <= fixed_results[i]:
                decreasing_count += 1
        
        decreasing_ratio = decreasing_count / (len(fixed_results) - 1)
        print(f"  递减趋势比例: {decreasing_ratio:.1%} ({'✅正确' if decreasing_ratio > 0.6 else '❌错误'})")
        
        # 简单可视化
        print(f"  决策曲线: {' '.join([f'{x:.1f}' for x in fixed_results])}")

if __name__ == "__main__":
    test_fixed_prompts() 