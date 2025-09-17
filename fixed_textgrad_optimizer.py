"""
真正有效的TextGrad Prompt优化器
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple, Any
from datetime import datetime
from scipy.stats import pearsonr

# TextGrad导入
try:
    import textgrad as tg
    from textgrad import Variable
    from textgrad.optimizer import TextualGradientDescent
    from textgrad.model import BlackboxLLM
    TEXTGRAD_AVAILABLE = True
    print("✅ TextGrad库成功导入")
except ImportError as e:
    TEXTGRAD_AVAILABLE = False
    print(f"❌ TextGrad库导入失败: {e}")
    raise ImportError("必须安装TextGrad库")

from decision_models.llm_agent import query_llm, parse_probability
from unified_experiment import UnifiedExperiment
from config import ENHANCED_SCENARIOS, LLM_MODELS

class FixedTextGradOptimizer:
    """修复后的TextGrad优化器 - 真正有效"""
    
    def __init__(self, scenario: str = "recovery_model", target_model: str = "gpt-4o-mini"):
        self.scenario = scenario
        self.config = ENHANCED_SCENARIOS[scenario]
        self.target_model = target_model
        
        # 设置TextGrad引擎
        tg.set_backward_engine("gpt-4o", override=True)
        self.optimizer_engine = tg.get_engine("gpt-4o")
        
        # 获取Bellman基线
        base_experiment = UnifiedExperiment(scenario)
        self.infection_probs = base_experiment.infection_probs
        self.bellman_optimal = base_experiment.run_bellman_multiperiod()
        
        print(f"🎯 TextGrad优化器初始化完成")
        print(f"📊 目标: 优化 {target_model} 的prompt以对齐Bellman最优策略")
        
        # 结果目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f"results/fixed_textgrad/{scenario}_{target_model}_{timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)

    def test_prompt_with_llm(self, prompt: str) -> Tuple[List[float], float]:
        """使用给定prompt测试LLM，返回决策和相关性"""
        
        decisions = []
        for prob in self.infection_probs:
            # 构建完整的查询
            full_prompt = f"""{prompt}

CURRENT SITUATION:
- Infection probability: {prob:.3f}
- Reward if healthy: {self.config['reward']} units
- Cost if infected: {self.config['cost']} units

Your probability of working:"""

            try:
                # 调用LLM
                response = query_llm(prob, self.target_model, full_prompt)
                decisions.append(response)
            except Exception as e:
                print(f"⚠️ LLM调用失败 (p={prob:.3f}): {e}")
                decisions.append(0.5)
        
        # 计算与Bellman的相关性
        try:
            correlation, _ = pearsonr(decisions, self.bellman_optimal)
            correlation = max(-1, min(1, correlation))
        except:
            correlation = 0.0
        
        return decisions, correlation

    def create_evaluation_function(self):
        """创建评估函数"""
        
        def evaluate_prompt(prompt_var: Variable) -> Variable:
            """评估prompt质量"""
            
            prompt_text = prompt_var.get_value()
            decisions, correlation = self.test_prompt_with_llm(prompt_text)
            
            # 检查经济直觉
            economic_logic_score = 0
            for i in range(len(decisions)-1):
                if decisions[i+1] <= decisions[i]:  # 风险增加，工作意愿应该下降
                    economic_logic_score += 1
            
            economic_logic_score /= max(1, len(decisions)-1)
            
            # 综合评分
            overall_score = correlation * 0.7 + economic_logic_score * 0.3
            
            # 生成反馈
            feedback_parts = []
            if correlation < 0.3:
                feedback_parts.append("improve alignment with optimal economic theory")
            if economic_logic_score < 0.5:
                feedback_parts.append("fix economic logic - higher risk should reduce work probability")
            if overall_score > 0.8:
                feedback_parts.append("good economic reasoning")
            
            feedback = f"Score: {overall_score:.3f}. Suggestions: {'; '.join(feedback_parts)}"
            
            return Variable(
                value=feedback,
                role_description="prompt evaluation feedback"
            )
        
        return evaluate_prompt

    def run_optimization(self, num_iterations: int = 5) -> Dict[str, Any]:
        """运行TextGrad优化"""
        
        print(f"\n🚀 开始真正的TextGrad优化 ({num_iterations} 轮)")
        print("=" * 60)
        
        # 初始prompt
        initial_prompt = """You are a rational economic agent deciding whether to work during a pandemic.

Calculate expected utility:
- Working: probability × reward - infection_risk × cost  
- Staying home: 0

Choose the option with higher expected utility.
Respond with only a number between 0.0 and 1.0."""

        # 创建TextGrad Variable
        prompt_var = Variable(
            initial_prompt,
            requires_grad=True,
            role_description="system prompt for economic decision making"
        )
        
        # 创建优化器
        optimizer = TextualGradientDescent(
            engine=self.optimizer_engine,
            parameters=[prompt_var]
        )
        
        # 创建评估函数
        eval_fn = self.create_evaluation_function()
        
        # 记录优化历史
        optimization_history = []
        
        # 评估baseline
        baseline_decisions, baseline_correlation = self.test_prompt_with_llm(initial_prompt)
        optimization_history.append({
            "iteration": 0,
            "prompt": initial_prompt,
            "correlation": baseline_correlation,
            "decisions": baseline_decisions
        })
        
        print(f"📊 Baseline相关性: {baseline_correlation:.3f}")
        
        best_correlation = baseline_correlation
        best_prompt = initial_prompt
        
        # 优化循环
        for iteration in range(1, num_iterations + 1):
            print(f"\n🔄 优化轮次 {iteration}/{num_iterations}")
            
            try:
                # 清空梯度
                optimizer.zero_grad()
                
                # 评估当前prompt
                eval_result = eval_fn(prompt_var)
                
                # 反向传播
                eval_result.backward()
                
                # 检查是否有梯度
                if prompt_var.gradients and len(prompt_var.gradients) > 0:
                    print("✅ 成功生成梯度信息")
                    
                    # 执行优化步骤
                    optimizer.step()
                    
                    # 测试新的prompt
                    new_prompt = prompt_var.get_value()
                    new_decisions, new_correlation = self.test_prompt_with_llm(new_prompt)
                    
                    print(f"📊 新相关性: {new_correlation:.3f}")
                    
                    # 记录历史
                    optimization_history.append({
                        "iteration": iteration,
                        "prompt": new_prompt,
                        "correlation": new_correlation,
                        "decisions": new_decisions,
                        "evaluation": eval_result.get_value()
                    })
                    
                    # 更新最佳结果
                    if new_correlation > best_correlation:
                        best_correlation = new_correlation
                        best_prompt = new_prompt
                        print(f"🎉 找到更好的prompt! 相关性: {best_correlation:.3f}")
                    
                else:
                    print("⚠️ 没有生成梯度，跳过此轮")
                    
            except Exception as e:
                print(f"❌ 优化失败: {e}")
        
        # 生成最终结果
        results = {
            "scenario": self.scenario,
            "target_model": self.target_model,
            "num_iterations": num_iterations,
            "baseline_correlation": baseline_correlation,
            "best_correlation": best_correlation,
            "improvement": best_correlation - baseline_correlation,
            "best_prompt": best_prompt,
            "optimization_history": optimization_history,
            "framework": "Fixed TextGrad (working version)"
        }
        
        # 保存结果
        self._save_results(results)
        
        print(f"\n✅ TextGrad优化完成!")
        print(f"📈 相关性改进: {results['improvement']:.3f}")
        print(f"📁 结果保存至: {self.results_dir}")
        
        return results

    def _save_results(self, results: Dict[str, Any]) -> None:
        """保存优化结果"""
        
        # 保存JSON结果
        results_file = os.path.join(self.results_dir, "fixed_textgrad_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        # 保存最优prompt
        best_prompt_file = os.path.join(self.results_dir, "optimized_prompt.txt")
        with open(best_prompt_file, 'w', encoding='utf-8') as f:
            f.write("=== 修复后TextGrad优化的最佳Prompt ===\n\n")
            f.write(f"目标模型: {results['target_model']}\n")
            f.write(f"场景: {results['scenario']}\n")
            f.write(f"基线相关性: {results['baseline_correlation']:.3f}\n")
            f.write(f"最佳相关性: {results['best_correlation']:.3f}\n")
            f.write(f"改进幅度: +{results['improvement']:.3f}\n\n")
            f.write("优化后的最佳Prompt:\n")
            f.write("=" * 50 + "\n")
            f.write(results['best_prompt'])
        
        print(f"💾 优化结果已保存")

def main():
    """主函数"""
    
    if not TEXTGRAD_AVAILABLE:
        print("❌ 必须安装TextGrad库")
        return
    
    # 创建优化器
    optimizer = FixedTextGradOptimizer(
        scenario="recovery_model",
        target_model="gpt-4o-mini"
    )
    
    # 运行优化
    results = optimizer.run_optimization(num_iterations=5)
    
    print(f"\n🎉 优化完成!")
    print(f"📈 相关性改进: {results['improvement']:.3f}")

if __name__ == "__main__":
    main() 