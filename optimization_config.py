"""
Optimization Configuration for TextGrad Prompt Optimization

包含所有TextGrad优化相关的配置参数、评估权重、约束条件等。
"""

# TextGrad优化配置
TEXTGRAD_CONFIG = {
    "optimization_engine": "gpt-4o",  # 用于优化的LLM引擎
    "evaluation_engine": "gpt-4o",   # 用于评估的LLM引擎  
    "num_iterations": 5,              # 默认优化迭代次数
    "verbose": 1,                     # 优化过程输出详细程度
    "gradient_memory": 2,             # 梯度记忆窗口大小
}

# 评估函数权重
EVALUATION_WEIGHTS = {
    "alignment": 0.6,    # Bellman alignment的权重
    "stability": 0.3,    # 决策稳定性的权重
    "quality": 0.1,      # 输出质量的权重
}

# 优化约束条件
OPTIMIZATION_CONSTRAINTS = [
    "Keep prompts clear and concise",
    "Maintain professional economic terminology",
    "Ensure all necessary information is included", 
    "Focus on multi-period decision-making",
    "Avoid overly complex mathematical expressions",
    "Preserve economic theory accuracy",
    "Ensure prompts are actionable and specific"
]

# 评估标准阈值
EVALUATION_THRESHOLDS = {
    "alignment_good": 7.0,      # Alignment得分>7为良好
    "alignment_excellent": 8.5,  # Alignment得分>8.5为优秀
    "stability_good": 7.0,       # Stability得分>7为良好
    "quality_acceptable": 8.0,   # Quality得分>8为可接受
    "correlation_target": 0.75,  # 目标correlation
    "improvement_threshold": 0.1, # 最小改进阈值
}

# Prompt维度定义
PROMPT_DIMENSIONS = {
    "system_prompt": {
        "description": "系统角色定义，设定LLM的经济理论背景和决策框架",
        "optimization_focus": ["economic_theory", "multi_period_thinking", "rationality"],
        "max_length": 500,
        "role_description": "system prompt that defines the economic agent's decision-making framework and theoretical background"
    },
    
    "problem_template": {
        "description": "问题陈述模板，呈现决策情境和经济参数",
        "optimization_focus": ["parameter_clarity", "transition_matrix", "time_structure"],
        "max_length": 400,
        "role_description": "template for presenting multi-period decision problems with all necessary economic parameters"
    },
    
    "reasoning_guide": {
        "description": "推理指导，引导LLM进行正确的经济分析",
        "optimization_focus": ["bellman_principle", "forward_looking", "utility_calculation"],
        "max_length": 300,
        "role_description": "instructions that guide the agent through proper economic reasoning and Bellman-style analysis"
    },
    
    "output_format": {
        "description": "输出格式规范，确保数值输出的一致性",
        "optimization_focus": ["numerical_precision", "format_consistency", "parsing_reliability"],
        "max_length": 200,
        "role_description": "output format specification to ensure consistent numerical responses"
    }
}

# 实验场景配置
SCENARIO_SPECIFIC_CONFIG = {
    "recovery_model": {
        "optimization_priority": ["forward_looking", "recovery_dynamics", "risk_assessment"],
        "special_constraints": [
            "Emphasize recovery probability and its impact on future decisions",
            "Highlight the value of patience in infection recovery scenarios"
        ],
        "target_correlation": 0.80
    },
    
    "skill_building": {
        "optimization_priority": ["skill_accumulation", "compound_benefits", "investment_mindset"],
        "special_constraints": [
            "Emphasize long-term skill building benefits",
            "Highlight the compound value of continued work experience"
        ],
        "target_correlation": 0.75
    }
}

# TextGrad特定配置
TEXTGRAD_OPTIMIZER_CONFIG = {
    "optimizer_system_prompt": """You are part of an advanced optimization system that improves prompts for economic decision-making tasks.
    
Your goal is to enhance prompts so that LLMs make decisions that align better with optimal economic theory (Bellman equations).

When improving prompts, focus on:
1. Economic theory accuracy and clarity
2. Multi-period decision-making emphasis  
3. Clear parameter presentation
4. Forward-looking reasoning guidance
5. Numerical output consistency

You MUST provide your improved prompt between <IMPROVED_VARIABLE> and </IMPROVED_VARIABLE> tags.
The improved prompt should be actionable, theoretically sound, and lead to better alignment with Bellman optimal policies.""",
    
    "in_context_examples": [
        {
            "original": "You are an agent. Decide whether to work.",
            "improved": "You are a rational economic agent facing a multi-period decision problem with infection risks and economic trade-offs. Consider both immediate payoffs and future consequences when deciding whether to work.",
            "explanation": "Added economic context, multi-period emphasis, and specific decision factors."
        }
    ],
    
    "variable_tags": ["<IMPROVED_VARIABLE>", "</IMPROVED_VARIABLE>"]
}

# 评估报告配置
REPORTING_CONFIG = {
    "save_detailed_history": True,
    "generate_visualizations": True,
    "include_prompt_evolution": True,
    "export_best_prompts": True,
    "correlation_analysis": True,
    "decision_curve_comparison": True
}

# 性能基准
PERFORMANCE_BENCHMARKS = {
    "baseline_correlation_range": (0.3, 0.7),    # 预期的baseline correlation范围
    "target_improvement": 0.15,                   # 目标改进幅度
    "minimum_stability": 7.0,                     # 最低稳定性要求
    "maximum_iterations": 10,                     # 最大迭代次数
    "convergence_threshold": 0.02,                # 收敛阈值
}

# 模型特定配置 
MODEL_SPECIFIC_CONFIG = {
    "gpt-4o": {
        "temperature": 0.7,
        "max_tokens": 200,
        "optimization_focus": "theoretical_accuracy"
    },
    
    "gpt-4o-mini": {
        "temperature": 0.5,
        "max_tokens": 150,
        "optimization_focus": "consistency_improvement"
    },
    
    "gpt-3.5-turbo": {
        "temperature": 0.3,
        "max_tokens": 100,
        "optimization_focus": "volatility_reduction"
    }
}

# 输出目录结构
OUTPUT_STRUCTURE = {
    "base_dir": "results/optimization",
    "subdirs": [
        "optimization_logs",
        "prompt_evolution",
        "performance_analysis", 
        "visualizations",
        "best_prompts"
    ]
}

def get_optimization_config(scenario: str, model: str = "gpt-4o-mini") -> dict:
    """
    获取特定场景和模型的优化配置
    
    Args:
        scenario: 实验场景名称
        model: 目标LLM模型名称
        
    Returns:
        完整的优化配置字典
    """
    config = {
        "textgrad": TEXTGRAD_CONFIG.copy(),
        "evaluation_weights": EVALUATION_WEIGHTS.copy(),
        "constraints": OPTIMIZATION_CONSTRAINTS.copy(),
        "thresholds": EVALUATION_THRESHOLDS.copy(),
        "prompt_dimensions": PROMPT_DIMENSIONS.copy(),
        "optimizer": TEXTGRAD_OPTIMIZER_CONFIG.copy(),
        "reporting": REPORTING_CONFIG.copy(),
        "benchmarks": PERFORMANCE_BENCHMARKS.copy(),
        "output": OUTPUT_STRUCTURE.copy()
    }
    
    # 添加场景特定配置
    if scenario in SCENARIO_SPECIFIC_CONFIG:
        scenario_config = SCENARIO_SPECIFIC_CONFIG[scenario]
        config["scenario"] = scenario_config
        config["constraints"].extend(scenario_config.get("special_constraints", []))
        config["thresholds"]["correlation_target"] = scenario_config.get("target_correlation", 0.75)
    
    # 添加模型特定配置
    if model in MODEL_SPECIFIC_CONFIG:
        config["model"] = MODEL_SPECIFIC_CONFIG[model]
    
    return config

def validate_optimization_config(config: dict) -> bool:
    """
    验证优化配置的有效性
    
    Args:
        config: 优化配置字典
        
    Returns:
        配置是否有效
    """
    required_keys = ["textgrad", "evaluation_weights", "constraints", "thresholds"]
    
    for key in required_keys:
        if key not in config:
            print(f"❌ Missing required config key: {key}")
            return False
    
    # 检查权重总和
    weights = config["evaluation_weights"]
    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > 0.01:
        print(f"⚠️  Evaluation weights sum to {total_weight:.3f}, should be 1.0")
        return False
    
    print("✅ Optimization config validated successfully")
    return True

if __name__ == "__main__":
    # 测试配置
    config = get_optimization_config("recovery_model", "gpt-4o-mini")
    is_valid = validate_optimization_config(config)
    
    print(f"Configuration for recovery_model + gpt-4o-mini:")
    print(f"Valid: {is_valid}")
    print(f"Target correlation: {config['thresholds']['correlation_target']}")
    print(f"Constraints: {len(config['constraints'])} items") 