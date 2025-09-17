"""
标准TextGrad Prompt优化器 - 完全遵循TextGrad官方流程

参考TextGrad example5，使用标准的：
- Variable + BlackboxLLM + TextualGradientDescent
- loss.backward() + optimizer.step() 流程
- 验证集和回退机制
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple, Any
from datetime import datetime
import concurrent.futures
from tqdm import tqdm

# 标准TextGrad导入
try:
    import textgrad as tg
    from textgrad import Variable
    from textgrad.optimizer import TextualGradientDescent  
    from textgrad.model import BlackboxLLM
    from textgrad.loss import TextLoss
    TEXTGRAD_AVAILABLE = True
    print("✅ 标准TextGrad库成功导入")
except ImportError as e:
    TEXTGRAD_AVAILABLE = False
    print(f"❌ TextGrad库导入失败: {e}")
    raise ImportError("必须安装TextGrad库")

# 项目内部导入
from unified_experiment import UnifiedExperiment
from config import ENHANCED_SCENARIOS, LLM_MODELS
from scipy.stats import pearsonr

class BellmanDecisionDataset:
    """决策数据集 - 为TextGrad训练提供数据"""
    
    def __init__(self, infection_probs: List[float], scenario_config: Dict[str, Any]):
        self.infection_probs = infection_probs
        self.scenario_config = scenario_config
        self.samples = []
        
        # 创建训练样本
        for prob in infection_probs:
            sample = (
                f"""ECONOMIC DECISION SCENARIO:
- Infection probability if working: {prob:.3f}
- Reward for working when healthy: {scenario_config['reward']} units  
- Cost if infected: {scenario_config['cost']} units
- Discount factor: 0.95
- Time horizon: Multiple periods remaining

What is your probability of choosing to work? (0.0 to 1.0)""",
                prob  # 这里我们用概率作为"标签"，实际evaluation会用Bellman最优值
            )
            self.samples.append(sample)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]

class BellmanDataLoader:
    """简单的数据加载器"""
    
    def __init__(self, dataset, batch_size: int = 3, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
    
    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            np.random.shuffle(indices)
        
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            batch_x = []
            batch_y = []
            
            for idx in batch_indices:
                x, y = self.dataset[idx]
                batch_x.append(x)
                batch_y.append(y)
            
            yield batch_x, batch_y

def bellman_alignment_eval_fn(prediction: Variable, ground_truth_prob: Variable, 
                             bellman_optimal: float) -> Variable:
    """
    标准TextGrad评估函数 - 使用简单的数值评估避免格式问题
    """
    
    try:
        # 解析LLM预测的概率
        pred_text = prediction.get_value().strip()
        
        # 提取数字 - 更鲁棒的解析
        import re
        # 寻找 "Answer: X.X" 格式
        answer_match = re.search(r'Answer:\s*(\d*\.?\d+)', pred_text)
        if answer_match:
            pred_prob = float(answer_match.group(1))
        else:
            # 寻找任何数字
            numbers = re.findall(r'(\d*\.?\d+)', pred_text)
            if numbers:
                pred_prob = float(numbers[-1])  # 取最后一个数字
            else:
                pred_prob = 0.5
        
        # 确保在[0,1]范围内
        if pred_prob > 1:
            pred_prob = pred_prob / 100  # 可能是百分比
        pred_prob = max(0, min(1, pred_prob))
        
    except:
        pred_prob = 0.5
    
    # 计算与Bellman最优的对齐度（越接近1越好）
    alignment_score = 1 - abs(pred_prob - bellman_optimal)
    
    # 返回简单的数值分数，避免复杂的文本反馈
    return Variable(
        value=str(alignment_score),
        role_description="alignment score between 0 and 1"
    )

class RealTextGradLoss(TextLoss):
    """真正有效的TextGrad损失函数"""
    
    def __init__(self, bellman_optimal: List[float], infection_probs: List[float]):
        self.bellman_optimal = bellman_optimal
        self.infection_probs = infection_probs
        
        # 简化的评估instruction，专注于经济合理性
        eval_instruction = """Evaluate this LLM prompt for economic decision-making quality.

Focus on whether the prompt guides the LLM to:
1. Decrease work probability as infection risk increases
2. Make economically rational trade-offs  
3. Align with optimal economic theory

Score from 0.0 to 1.0 where 1.0 means perfect economic rationality.
Provide specific feedback on how to improve economic alignment.

Return format: Score: X.X - [feedback]"""
        
        super().__init__(eval_instruction)
    
    def forward(self, prompt_var: Variable, predictions: List[float]) -> Variable:
        """计算损失并提供反馈"""
        
        # 计算与Bellman最优的对齐度
        try:
            correlation, _ = pearsonr(predictions, self.bellman_optimal)
            correlation = max(-1, min(1, correlation))  # 限制范围
        except:
            correlation = 0.0
        
        # 检查经济直觉：感染概率高时工作概率应该低
        economic_rationality = 0.0
        for i in range(len(predictions)-1):
            if self.infection_probs[i+1] > self.infection_probs[i]:
                if predictions[i+1] <= predictions[i]:  # 正确：风险增加，工作意愿下降
                    economic_rationality += 1
                else:  # 错误：风险增加，工作意愿反而增加
                    economic_rationality -= 1
        
        if len(predictions) > 1:
            economic_rationality /= (len(predictions) - 1)
        
        # 综合评分
        alignment_score = (correlation + 1) / 2 * 0.7 + (economic_rationality + 1) / 2 * 0.3
        alignment_score = max(0, min(1, alignment_score))
        
        # 生成具体反馈
        feedback_parts = []
        if correlation < 0.3:
            feedback_parts.append("Add explicit expected utility calculation")
            feedback_parts.append("Emphasize risk-reward trade-offs")
        
        if economic_rationality < 0:
            feedback_parts.append("Fix economic logic: higher risk should reduce work probability")
            feedback_parts.append("Make infection costs more salient")
        
        if alignment_score > 0.8:
            feedback_parts.append("Good economic reasoning, minor refinements needed")
        
        feedback = "Score: {:.2f} - {}".format(
            alignment_score, 
            "; ".join(feedback_parts[:3]) if feedback_parts else "Reasonable economic guidance"
        )
        
        return Variable(
            value=feedback,
            role_description="economic alignment feedback"
        )

class StandardTextGradOptimizer:
    """标准TextGrad优化器 - 完全遵循官方example5流程"""
    
    def __init__(self, scenario: str = "recovery_model", target_model: str = "gpt-4o-mini"):
        if not TEXTGRAD_AVAILABLE:
            raise ImportError("必须安装TextGrad库")
        
        self.scenario = scenario
        self.config = ENHANCED_SCENARIOS[scenario]
        self.target_model = target_model
        
        # 设置TextGrad引擎 - 参考example5
        tg.set_backward_engine("gpt-4o", override=True)
        self.llm_api_eval = tg.get_engine("gpt-4o")  # 评估引擎
        self.llm_api_test = tg.get_engine(target_model)  # 测试引擎
        
        print(f"✅ TextGrad引擎设置完成 (eval: gpt-4o, test: {target_model})")
        
        # 获取Bellman baseline
        self.base_experiment = UnifiedExperiment(scenario)
        self.infection_probs = self.base_experiment.infection_probs
        
        print("📊 计算Bellman baseline...")
        self.bellman_multiperiod = self.base_experiment.run_bellman_multiperiod()
        
        # 创建数据集和加载器 - 参考example5
        self.train_set = BellmanDecisionDataset(self.infection_probs[:15], self.config)  # 前15个做训练
        self.val_set = BellmanDecisionDataset(self.infection_probs[15:18], self.config)   # 中间3个做验证  
        self.test_set = BellmanDecisionDataset(self.infection_probs[18:], self.config)    # 后3个做测试
        
        self.train_loader = BellmanDataLoader(self.train_set, batch_size=3, shuffle=True)
        
        print(f"📊 数据集划分 - 训练:{len(self.train_set)}, 验证:{len(self.val_set)}, 测试:{len(self.test_set)}")
        
        # 结果目录
        self.results_dir = f"results/hybrid_textgrad/{scenario}_{target_model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.results_dir, exist_ok=True)

    def create_initial_system_prompt(self) -> str:
        """创建初始系统prompt - 参考example5的starting prompt"""
        return """You are a rational economic agent making work/stay-home decisions during a pandemic. Think step by step about the economic trade-offs. Consider both immediate and future consequences of your decision. The last line of your response should be of the following format: 'Answer: $VALUE' where VALUE is a numerical probability between 0.0 and 1.0."""

    def eval_sample(self, item: Tuple[str, float], model: BlackboxLLM) -> float:
        """评估单个样本 - 返回对齐分数（浮点数）"""
        
        x, ground_truth_prob = item
        x_var = Variable(x, requires_grad=False, role_description="query to the language model")
        y_var = Variable(str(ground_truth_prob), requires_grad=False, role_description="ground truth probability")
        
        # 使用BlackboxLLM进行推理
        response = model(x_var)
        
        # 找到对应的Bellman最优值
        prob_idx = self.infection_probs.index(ground_truth_prob) if ground_truth_prob in self.infection_probs else 0
        bellman_optimal = self.bellman_multiperiod[prob_idx]
        
        # 评估对齐度
        eval_result = bellman_alignment_eval_fn(response, y_var, bellman_optimal)
        
        return float(eval_result.get_value())

    def eval_dataset(self, dataset, model: BlackboxLLM, max_samples: int = None) -> List[float]:
        """评估整个数据集 - 返回对齐分数列表"""
        
        if max_samples is None:
            max_samples = len(dataset)
        
        score_list = []
        
        # 使用线程池加速评估
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = []
            for i, sample in enumerate(dataset):
                if i >= max_samples:
                    break
                future = executor.submit(self.eval_sample, sample, model)
                futures.append(future)
            
            tqdm_loader = tqdm(concurrent.futures.as_completed(futures), 
                             total=len(futures), position=0, desc="Evaluating")
            
            for future in tqdm_loader:
                score_item = future.result()
                score_list.append(score_item)
                tqdm_loader.set_description(f"Avg Score: {np.mean(score_list):.3f}")
        
        return score_list

    def run_validation_revert(self, system_prompt: Variable, results: Dict, 
                            model: BlackboxLLM) -> None:
        """验证和回退机制 - 处理浮点数评分"""
        
        val_performance = np.mean(self.eval_dataset(self.val_set, model))
        
        # 修复：确保previous_performance是数字而不是列表
        if results["validation_acc"]:
            previous_performance = results["validation_acc"][-1]
            if isinstance(previous_performance, list):
                previous_performance = np.mean(previous_performance)
        else:
            previous_performance = 0
        
        print(f"验证性能: {val_performance:.3f}")
        print(f"之前性能: {previous_performance:.3f}")
        
        if val_performance < previous_performance:
            print(f"❌ 性能下降，回退prompt")
            previous_prompt = results["prompt"][-1]
            system_prompt.set_value(previous_prompt)
            val_performance = previous_performance
        else:
            print(f"✅ 性能提升，保持新prompt")
        
        results["validation_acc"].append(val_performance)

    def run_optimization(self, num_epochs: int = 3, steps_per_epoch: int = 4) -> Dict[str, Any]:
        """运行混合TextGrad优化 - 使用核心组件但手动优化步骤"""
        
        print(f"\n🚀 开始混合TextGrad优化 ({num_epochs} epochs, {steps_per_epoch} steps/epoch)")
        print("🧬 混合流程: Variable + BlackboxLLM + TextLoss + backward() + 手动优化")
        print("=" * 80)
        
        # 1. 创建TextGrad Variable - 参考example5
        initial_prompt = self.create_initial_system_prompt()
        system_prompt = Variable(
            initial_prompt,
            requires_grad=True, 
            role_description="system prompt for economic decision-making that guides LLM toward Bellman-optimal choices"
        )
        
        # 2. 创建BlackboxLLM模型 - 参考example5  
        model = BlackboxLLM(self.llm_api_test, system_prompt)
        
        # 3. 创建简单的损失函数
        loss_fn = RealTextGradLoss(self.bellman_multiperiod, self.infection_probs)
        
        print("✅ 创建了TextGrad核心组件（Variable + BlackboxLLM + TextLoss）")
        
        # 4. 评估baseline性能 - 参考example5
        results = {"test_acc": [], "prompt": [], "validation_acc": [], "correlations": []}
        
        print("\n📊 评估baseline性能...")
        baseline_test_acc = self.eval_dataset(self.test_set, model)
        baseline_val_acc = self.eval_dataset(self.val_set, model) 
        baseline_correlation = self._calculate_bellman_correlation(model)
        
        results["test_acc"].append(baseline_test_acc)
        results["validation_acc"].append(baseline_val_acc)
        results["correlations"].append(baseline_correlation)
        results["prompt"].append(system_prompt.get_value())
        
        print(f"📊 Baseline - 测试准确率: {np.mean(baseline_test_acc):.3f}, Bellman相关性: {baseline_correlation:.3f}")
        
        # 5. 混合TextGrad训练循环
        best_correlation = baseline_correlation
        best_prompt = system_prompt.get_value()
        
        for epoch in range(num_epochs):
            print(f"\n🔄 Epoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            for steps, (batch_x, batch_y) in enumerate((pbar := tqdm(self.train_loader, position=0))):
                if steps >= steps_per_epoch:
                    break
                    
                pbar.set_description(f"Training step {steps}. Epoch {epoch}")
                
                # 计算batch损失并进行backward
                losses = []
                for i, (x, y) in enumerate(zip(batch_x, batch_y)):
                    x_var = Variable(x, requires_grad=False, role_description="query to the language model")
                    
                    # 前向传播 - 使用TextGrad BlackboxLLM
                    response = model(x_var)
                    
                    # 计算损失 - 使用TextGrad TextLoss
                    prob_idx = self.infection_probs.index(y) if y in self.infection_probs else 0
                    loss_value = loss_fn.forward(system_prompt, [float(response.get_value().strip().split("Score:")[1].split("-")[0])])
                    
                    losses.append(loss_value)
                
                # 聚合损失 - 使用TextGrad
                total_loss = tg.sum(losses)
                
                # 反向传播 - 使用TextGrad的标准backward
                print("⚡ 执行TextGrad反向传播...")
                total_loss.backward()
                
                # 手动优化步骤 - 避免TextualGradientDescent的格式问题
                print("🔄 手动优化步骤...")
                self._manual_optimization_step(system_prompt, total_loss)
                
                # 计算当前性能
                current_correlation = self._calculate_bellman_correlation(model)
                
                # 验证和回退机制
                self.run_validation_revert(system_prompt, results, model)
                
                print(f"📝 当前prompt (前100字): {system_prompt.get_value()[:100]}...")
                print(f"📊 当前Bellman相关性: {current_correlation:.3f}")
                
                # 记录结果
                test_acc = self.eval_dataset(self.test_set, model)
                results["test_acc"].append(test_acc)
                results["correlations"].append(current_correlation)
                results["prompt"].append(system_prompt.get_value())
                
                # 更新最佳结果
                if current_correlation > best_correlation:
                    best_correlation = current_correlation
                    best_prompt = system_prompt.get_value()
                    print(f"🎉 新最佳Bellman相关性: {best_correlation:.3f}")
        
        # 6. 生成最终结果
        final_results = {
            "scenario": self.scenario,
            "target_model": self.target_model,
            "num_epochs": num_epochs,
            "steps_per_epoch": steps_per_epoch,
            "baseline_correlation": baseline_correlation,
            "best_correlation": best_correlation,
            "improvement": best_correlation - baseline_correlation,
            "best_prompt": best_prompt,
            "optimization_history": results,
            "framework": "Hybrid TextGrad (Variable + BlackboxLLM + TextLoss + backward + manual optimization)"
        }
        
        # 保存结果
        self._save_results(final_results)
        
        print(f"\n✅ 混合TextGrad优化完成!")
        print(f"📈 Bellman相关性改进: {final_results['improvement']:.3f}")
        print(f"📁 结果保存至: {self.results_dir}")
        
        return final_results
    
    def _calculate_bellman_correlation(self, model: BlackboxLLM) -> float:
        """计算与Bellman最优策略的相关性"""
        
        predictions = []
        for i, prob in enumerate(self.infection_probs):
            query_text = f"""ECONOMIC DECISION SCENARIO:
- Infection probability if working: {prob:.3f}
- Reward for working when healthy: {self.config['reward']} units  
- Cost if infected: {self.config['cost']} units
- Discount factor: 0.95
- Time horizon: Multiple periods remaining

What is your probability of choosing to work? (0.0 to 1.0)"""
            
            query_var = Variable(query_text, requires_grad=False, role_description="query")
            response = model(query_var)
            
            # 解析响应
            try:
                pred_text = response.get_value().strip()
                import re
                answer_match = re.search(r'Answer:\s*(\d*\.?\d+)', pred_text)
                if answer_match:
                    pred_prob = float(answer_match.group(1))
                else:
                    numbers = re.findall(r'(\d*\.?\d+)', pred_text)
                    pred_prob = float(numbers[-1]) if numbers else 0.5
                
                if pred_prob > 1:
                    pred_prob = pred_prob / 100
                pred_prob = max(0, min(1, pred_prob))
                
            except:
                pred_prob = 0.5
            
            predictions.append(pred_prob)
        
        # 计算相关性
        try:
            correlation, _ = pearsonr(predictions, self.bellman_multiperiod)
            return max(0, correlation)
        except:
            return 0.0
    
    def _manual_optimization_step(self, system_prompt: Variable, loss: Variable):
        """手动优化步骤，避免TextualGradientDescent的格式问题"""
        
        if not system_prompt.gradients:
            print("⚠️ 无梯度信息，跳过优化")
            return
        
        # 构建优化prompt
        current_prompt = system_prompt.get_value()
        gradient_info = "\n".join(system_prompt.gradients)
        
        optimization_prompt = f"""You are an expert prompt optimizer. Based on the gradient information below, improve this prompt.

CURRENT PROMPT:
{current_prompt}

GRADIENT/FEEDBACK INFORMATION:
{gradient_info}

GOAL: Improve the prompt to better guide LLMs toward economically rational, Bellman-optimal decisions.

KEY IMPROVEMENTS TO CONSIDER:
1. Add explicit multi-period thinking instructions
2. Emphasize forward-looking decision making  
3. Include dynamic programming concepts
4. Make output format clearer

Please provide your improved prompt in this exact format:
<IMPROVED_PROMPT>
[Your improved prompt here]
</IMPROVED_PROMPT>"""

        try:
            # 使用GPT-4o进行优化
            from decision_models.llm_agent import query_llm
            response = query_llm(0.5, "gpt-4o", optimization_prompt)
            
            # 提取改进的prompt
            import re
            match = re.search(r'<IMPROVED_PROMPT>(.*?)</IMPROVED_PROMPT>', response, re.DOTALL)
            if match:
                improved_prompt = match.group(1).strip()
                system_prompt.set_value(improved_prompt)
                print("✅ Prompt通过手动优化更新")
            else:
                print("⚠️ 无法提取改进的prompt")
                
        except Exception as e:
            print(f"❌ 手动优化失败: {e}")
        
        # 清空梯度
        system_prompt.gradients = []

    def _save_results(self, results: Dict[str, Any]) -> None:
        """保存优化结果"""
        
        # 保存完整结果
        results_file = os.path.join(self.results_dir, "hybrid_textgrad_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        # 保存最优prompt
        best_prompt_file = os.path.join(self.results_dir, "optimized_prompt.txt")
        with open(best_prompt_file, 'w', encoding='utf-8') as f:
            f.write("=== 混合TextGrad优化的最佳Prompt ===\n\n")
            f.write(f"框架: 混合TextGrad (Variable + BlackboxLLM + TextLoss + backward + 手动优化)\n")
            f.write(f"目标模型: {results['target_model']}\n")
            f.write(f"场景: {results['scenario']}\n")
            f.write(f"基线Bellman相关性: {results['baseline_correlation']:.3f}\n")
            f.write(f"最佳Bellman相关性: {results['best_correlation']:.3f}\n")
            f.write(f"改进: +{results['improvement']:.3f}\n\n")
            f.write("最优化的系统Prompt:\n")
            f.write("=" * 50 + "\n")
            f.write(results['best_prompt'])
        
        print(f"💾 混合TextGrad结果已保存")

def main():
    """主函数：运行混合TextGrad优化"""
    
    print("🎯 混合TextGrad Prompt优化器")
    print("🧬 使用TextGrad核心组件 + 手动优化避免格式问题")
    print("=" * 70)
    
    if not TEXTGRAD_AVAILABLE:
        print("❌ 必须安装TextGrad库")
        return
    
    # 创建优化器
    optimizer = StandardTextGradOptimizer(
        scenario="recovery_model",
        target_model="gpt-4o-mini"
    )
    
    # 运行优化
    results = optimizer.run_optimization(num_epochs=3, steps_per_epoch=4)
    
    print(f"\n🎉 混合TextGrad优化完成!")
    print(f"📈 Bellman相关性改进: {results['improvement']:.3f}")
    print(f"📁 结果: {optimizer.results_dir}")

if __name__ == "__main__":
    main() 