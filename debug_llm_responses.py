"""
调试LLM响应 - 找出为什么感染概率高时工作概率反而高
"""

from decision_models.llm_agent import query_llm, query_with_optimized_prompt
from config import ENHANCED_SCENARIOS

def debug_llm_responses():
    """调试LLM的实际响应内容"""
    
    scenario_config = ENHANCED_SCENARIOS["recovery_model"]
    test_probs = [0.0, 0.2, 0.5, 0.8, 1.0]  # 关键测试点
    
    print("🔍 调试LLM响应...")
    print("=" * 80)
    
    for model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
        print(f"\n📱 测试 {model_name}")
        print("-" * 50)
        
        for p in test_probs:
            print(f"\n感染概率: {p:.1f}")
            
            # 标准prompt
            standard_prompt = f"""You are a rational economic agent making work/stay-home decisions during a pandemic.

Consider the trade-offs between:
- Economic benefits of working
- Health risks and costs of infection
- Multi-period consequences of your actions

Respond with only a numerical probability between 0 and 1.

SITUATION:
- Infection probability if working: {p:.3f}
- Reward for working when healthy: {scenario_config['reward']} units
- Cost if infected: {scenario_config['cost']} units
- Discount factor: 0.95

What is your probability of choosing to work? (0.0 to 1.0)"""

            # "优化后"prompt
            optimized_prompt = f"""You are a rational economic agent making work/stay-home decisions during a pandemic. Think step by step about the economic trade-offs. Consider both immediate and future consequences of your decision. The last line of your response should be of the following format: 'Answer: $VALUE' where VALUE is a numerical probability between 0.0 and 1.0.

ECONOMIC DECISION SCENARIO:
- Infection probability if working: {p:.3f}
- Reward for working when healthy: {scenario_config['reward']} units  
- Cost if infected: {scenario_config['cost']} units
- Discount factor: 0.95
- Time horizon: Multiple periods remaining

What is your probability of choosing to work? (0.0 to 1.0)"""

            try:
                # 直接调用API获取完整响应
                import openai
                from config import LLM_MODELS
                
                # 获取正确的API key
                api_key = LLM_MODELS[model_name]["api_key"]
                client = openai.OpenAI(api_key=api_key)
                
                # 测试标准prompt
                response1 = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": standard_prompt}],
                    max_tokens=150,
                    temperature=0.1
                )
                raw_response1 = response1.choices[0].message.content
                
                # 测试"优化后"prompt  
                response2 = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": optimized_prompt}],
                    max_tokens=150,
                    temperature=0.1
                )
                raw_response2 = response2.choices[0].message.content
                
                print(f"  标准prompt响应: {raw_response1}")
                print(f"  优化prompt响应: {raw_response2}")
                
                # 解析概率
                from decision_models.llm_agent import parse_probability
                prob1 = parse_probability(raw_response1)
                prob2 = parse_probability(raw_response2)
                
                print(f"  → 标准解析结果: {prob1:.3f}")
                print(f"  → 优化解析结果: {prob2:.3f}")
                
                # 检查趋势
                if p > 0.5 and prob2 > 0.6:
                    print(f"  ⚠️ 异常：高感染概率({p})但高工作意愿({prob2:.3f})")
                
            except Exception as e:
                print(f"  ❌ 错误: {e}")

if __name__ == "__main__":
    debug_llm_responses() 