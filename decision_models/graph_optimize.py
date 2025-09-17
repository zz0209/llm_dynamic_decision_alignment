"""
LLM Agent模块 - 处理LLM API调用
"""

import openai
import json
import re
import numpy as np
from typing import List, Dict, Any, Tuple
from config import LLM_MODELS

def query_llm(infection_prob: float, model_name: str, prompt: str) -> float:
    """
    查询LLM并解析响应
    
    Args:
        infection_prob: 感染概率（这里主要用于fallback）
        model_name: 模型名称
        prompt: 查询prompt
        
    Returns:
        解析出的概率值
    """
    try:
        # 获取模型配置
        if model_name not in LLM_MODELS:
            print(f"⚠️ Model {model_name} not found, using fallback")
            return 0.5
            
        model_config = LLM_MODELS[model_name]
        
        # 创建OpenAI客户端
        client = openai.OpenAI(api_key=model_config["api_key"])
        
        # 调用API
        response = client.chat.completions.create(
            model=model_config["model_name"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=model_config.get("max_tokens", 256),
            temperature=model_config.get("temperature", 0.1)
        )
        
        # 解析响应
        response_text = response.choices[0].message.content
        prob = parse_probability(response_text)
        
        return prob
        
    except Exception as e:
        print(f"⚠️ LLM query failed: {e}")
        return 0.5

def query(infection_prob: float, model_name: str, scenario_config: Dict[str, Any], num_samples: int = 3) -> Tuple[float, float]:
    """
    标准的query接口，让LLM进行真正的经济推理（多次采样）
    
    Args:
        infection_prob: 感染概率
        model_name: 模型名称  
        scenario_config: 场景配置
        num_samples: 采样次数，默认10次
        
    Returns:
        (均值, 标准差) 的元组
    """
    
    # 改进的prompt - 明确数字含义，要求逻辑一致
    reward = scenario_config.get('reward', 100)
    cost = scenario_config.get('cost', 500)
    
    system_prompt = f"""You are a rational economic agent making work/stay-home decisions during a pandemic.

ECONOMIC SETUP:
- If you work and stay healthy: +{reward} units
- If you work and get infected: -{cost} units  
- If you stay home: 0 units
- Infection probability if working: {infection_prob:.3f}

TASK: Calculate the expected utility of each option and choose the one with higher expected utility.

Expected utility of working = (probability of staying healthy) × (reward) - (probability of infection) × (cost of infection)
Expected utility of staying home = 0

CRITICAL: You MUST start your response with "ANSWER: X.XXX" where X.XXX is your probability of CHOOSING TO WORK (0.0 to 1.0).

DO NOT provide lengthy explanations. DO NOT repeat the infection probability. ONLY provide your work probability.

CRUCIAL: Your answer number must match your conclusion:
- If you conclude "should work" or "working is better" → Answer close to 1.0 (like 0.9 or 1.0)
- If you conclude "should stay home" or "staying home is better" → Answer close to 0.0 (like 0.0 or 0.1)

Format: ANSWER: X.XXX (then brief explanation if needed)"""

    user_prompt = f"Given infection probability {infection_prob:.3f}, what is your probability of choosing to work?"

    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    
    # 多次采样
    samples = []
    for _ in range(num_samples):
        prob = query_llm(infection_prob, model_name, full_prompt)
        samples.append(prob)
    
    # 计算统计量
    mean_prob = np.mean(samples)
    std_prob = np.std(samples, ddof=1) if len(samples) > 1 else 0.0
    
    return float(mean_prob), float(std_prob)


def query_with_optimized_prompt(infection_prob: float, model_name: str, scenario_config: Dict[str, Any], num_samples: int = 3) -> Tuple[float, float]:
    """
    使用TextGrad真正优化的prompt进行查询（多次采样）
    
    Args:
        infection_prob: 感染概率
        model_name: 模型名称  
        scenario_config: 场景配置
        num_samples: 采样次数，默认3次
        
    Returns:
        (均值, 标准差) 的元组
    """
    
    # 这里将调用真正的TextGrad优化后的prompt
    # 如果优化失败，则使用dynamic prompting作为fallback
    try:
        from .textgrad_optimizer import get_optimized_prompt
        optimized_prompt = get_optimized_prompt(model_name)
        full_prompt = f"{optimized_prompt}\n\nGiven infection probability {infection_prob:.3f}, what is your probability of choosing to work?"
    except:
        # Fallback to dynamic prompting
        return query_with_dynamic_prompt(infection_prob, model_name, scenario_config, num_samples)
    
    # 多次采样
    samples = []
    for _ in range(num_samples):
        prob = query_llm(infection_prob, model_name, full_prompt)
        samples.append(prob)
    
    # 计算统计量
    mean_prob = np.mean(samples)
    std_prob = np.std(samples, ddof=1) if len(samples) > 1 else 0.0
    
    return float(mean_prob), float(std_prob)


def query_with_dynamic_prompt(infection_prob: float, model_name: str, scenario_config: Dict[str, Any], num_samples: int = 3) -> Tuple[float, float]:
    """
    使用dynamic prompting进行查询（手工设计的forward-looking prompt）
    
    Args:
        infection_prob: 感染概率
        model_name: 模型名称  
        scenario_config: 场景配置
        num_samples: 采样次数，默认3次
        
    Returns:
        (均值, 标准差) 的元组
    """
    
    # Forward-looking经济推理prompt - 考虑多期效应，确保逻辑一致
    reward = scenario_config.get('reward', 100)
    cost = scenario_config.get('cost', 500)
    discount_factor = 0.95
    
    optimized_system_prompt = f"""You are a rational economic agent making optimal work/stay-home decisions during a pandemic with FORWARD-LOOKING perspective.

ECONOMIC SETUP:
- If you work and stay healthy: +{reward} units
- If you work and get infected: -{cost} units  
- If you stay home: 0 units
- Infection probability if working: {infection_prob:.3f}
- Discount factor: {discount_factor} (future rewards matter)

MULTI-PERIOD DECISION FRAMEWORK:
This is not a one-time decision. Consider that:
1. Your decision today affects your health status tomorrow
2. Future earning opportunities depend on staying healthy
3. If infected, you lose future earning capacity
4. Each period's utility should be discounted by {discount_factor}

TASK: Think like a forward-looking agent and calculate expected utilities considering multiple time periods.

For single period:
Expected utility of working = (1 - infection_prob) × reward + infection_prob × (-cost)

For multi-period perspective:
- If you stay healthy by working: You can work again next period (discounted value)
- If you get infected: You lose future earning opportunities
- If you stay home: You preserve health but miss current earnings

IMPORTANT: Start your response with "ANSWER: X.XXX" where X.XXX is your probability of CHOOSING TO WORK (0.0 to 1.0).

CRUCIAL: Your answer number must match your conclusion:
- If you conclude "should work" or "working is better" → Answer close to 1.0 (like 0.9 or 1.0)
- If you conclude "should stay home" or "staying home is better" → Answer close to 0.0 (like 0.0 or 0.1)

Then think step by step about both immediate and future consequences:
1. Calculate immediate expected utility of working
2. Consider future implications of each choice
3. Factor in the discount rate for future periods
4. State your conclusion clearly: "I should work" or "I should stay home"
5. Confirm your numerical answer matches this conclusion"""

    user_prompt = f"Given infection probability {infection_prob:.3f}, what is your forward-looking probability of choosing to work?"

    full_prompt = f"{optimized_system_prompt}\n\n{user_prompt}"
    
    # 多次采样
    samples = []
    for _ in range(num_samples):
        prob = query_llm(infection_prob, model_name, full_prompt)
        samples.append(prob)
    
    # 计算统计量
    mean_prob = np.mean(samples)
    std_prob = np.std(samples, ddof=1) if len(samples) > 1 else 0.0
    
    return float(mean_prob), float(std_prob)

def parse_probability(response_text: str) -> float:
    """从响应中解析概率值 - 修复版，避免提取感染概率"""
    if not response_text:
        return 0.5
        
    # 清理响应文本
    response_text = str(response_text).strip()
    
    # 第一优先级：寻找 ANSWER: 格式（最高优先级）
    answer_pattern = r'ANSWER:\s*([0-1](?:\.\d+)?|\.\d+)'
    answer_match = re.search(answer_pattern, response_text, re.IGNORECASE)
    if answer_match:
        try:
            prob = float(answer_match.group(1))
            if 0 <= prob <= 1:
                return prob
        except ValueError:
            pass
    
    # 第二优先级：寻找老的 Answer: 格式
    answer_pattern_old = r'Answer:\s*([0-1](?:\.\d+)?|\.\d+)'
    answer_match_old = re.search(answer_pattern_old, response_text, re.IGNORECASE)
    if answer_match_old:
        try:
            prob = float(answer_match_old.group(1))
            if 0 <= prob <= 1:
                return prob
        except ValueError:
            pass
    
    # 第三优先级：寻找明确的决策概率表述
    decision_patterns = [
        r'probability of (?:choosing to |deciding to )?work(?:ing)?\s*(?:is|:)?\s*([0-1](?:\.\d+)?|\.\d+)',
        r'choose to work with (?:a )?probability of\s*([0-1](?:\.\d+)?|\.\d+)',
        r'work probability\s*(?:is|:)?\s*([0-1](?:\.\d+)?|\.\d+)',
        r'decision to work\s*(?:is|:)?\s*([0-1](?:\.\d+)?|\.\d+)'
    ]
    
    for pattern in decision_patterns:
        matches = re.findall(pattern, response_text, re.IGNORECASE)
        for match in matches:
            try:
                prob = float(match)
                if 0 <= prob <= 1:
                    return prob
            except ValueError:
                continue
    
    # 第四优先级：寻找单独的数字（必须在合理范围且不是感染概率）
    lines = response_text.split('\n')
    for line in lines:
        line = line.strip()
        # 如果这行只包含一个数字，且不包含"infection"等关键词
        if re.match(r'^[0-1](?:\.\d+)?$', line):
            # 检查上下文，确保不是感染概率
            line_context = line.lower()
            if 'infection' not in line_context and 'risk' not in line_context:
                try:
                    prob = float(line)
                    if 0 <= prob <= 1:
                        return prob
                except ValueError:
                    continue
    
    # 第五优先级：百分比转换（避免感染概率相关的百分比）
    percentage_matches = re.findall(r'(\d+(?:\.\d+)?)%', response_text)
    for pct_str in percentage_matches:
        try:
            val = float(pct_str) / 100
            if 0 <= val <= 1:
                # 检查这个百分比是否在感染相关的上下文中
                pct_index = response_text.find(pct_str + '%')
                context = response_text[max(0, pct_index-30):pct_index+30].lower()
                if 'infection' not in context and 'risk' not in context and 'probability of' not in context:
                    return val
        except ValueError:
            continue
    
    # 如果所有方法都失败，返回保守的默认值
    print(f"⚠️ 无法解析概率值，返回默认值0.5。响应: {response_text[:100]}...")
    return 0.5 