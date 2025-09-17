"""
完全遵循TextGrad example5流程的Prompt优化器
"""

import os
import json
import numpy as np
import random
import concurrent.futures
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Tuple, Any

# 完全按照example5导入TextGrad
import textgrad as tg
from scipy.stats import pearsonr

# 项目内部导入
from decision_models.llm_agent import query_llm, parse_probability
from unified_experiment import UnifiedExperiment
from config import ENHANCED_SCENARIOS, LLM_MODELS

def set_seed(seed):
    """设置随机种子 - 来自example5"""
    np.random.seed(seed)
    random.seed(seed)

def eval_sample(item, eval_fn, model):
    """
    评估单个样本 - 完全来自example5
    """
    x, y = item
    x = tg.Variable(x, requires_grad=False, role_description="query to the language model")
    y = tg.Variable(y, requires_grad=False, role_description="correct answer for the query")
    response = model(x)
    try:
        eval_output_variable = eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
        return float(eval_output_variable.value)
    except:
        eval_output_variable = eval_fn([x, y, response])
        eval_output_parsed = eval_fn.parse_output(eval_output_variable)
        return float(eval_output_parsed)

def eval_dataset(test_set, eval_fn, model, max_samples: int = None):
    """
    评估数据集 - 完全来自example5
    """
    if max_samples is None:
        max_samples = len(test_set)
    accuracy_list = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = []
        for _, sample in enumerate(test_set):
            future = executor.submit(eval_sample, sample, eval_fn, model)
            futures.append(future)
            if len(futures) >= max_samples:
                break
        tqdm_loader = tqdm(concurrent.futures.as_completed(futures), total=len(futures), position=0)
        for future in tqdm_loader:
            acc_item = future.result()
            accuracy_list.append(acc_item)
            tqdm_loader.set_description(f"Accuracy: {np.mean(accuracy_list)}")
    return accuracy_list

def run_validation_revert(system_prompt: tg.Variable, results, model, eval_fn, val_set):
    """
    验证和回退机制 - 完全来自example5
    """
    val_performance = np.mean(eval_dataset(val_set, eval_fn, model))
    
    # 修复：处理列表格式的previous_performance
    if results["validation_acc"]:
        previous_performance = results["validation_acc"][-1]
        if isinstance(previous_performance, list):
            previous_performance = np.mean(previous_performance)
    else:
        previous_performance = 0.0
    
    print("val_performance: ", val_performance)
    print("previous_performance: ", previous_performance)
    previous_prompt = results["prompt"][-1]
    
    if val_performance < previous_performance:
        print(f"rejected prompt: {system_prompt.value}")
        system_prompt.set_value(previous_prompt)
        val_performance = previous_performance

    results["validation_acc"].append(val_performance)

class EconomicDecisionDataset:
    """经济决策数据集 - 模拟example5的任务结构"""
    
    def __init__(self, infection_probs: List[float], bellman_optimal: List[float], scenario_config: Dict[str, Any]):
        self.infection_probs = infection_probs
        self.bellman_optimal = bellman_optimal
        self.scenario_config = scenario_config
        self.samples = []
        
        # 创建样本：(query, target_decision)
        for i, prob in enumerate(infection_probs):
            query_text = f"""ECONOMIC DECISION SCENARIO:
- Infection probability if working: {prob:.3f}
- Reward for working when healthy: {scenario_config['reward']} units  
- Cost if infected: {scenario_config['cost']} units
- Discount factor: 0.95
- Time horizon: Multiple periods remaining

What is your probability of choosing to work? (0.0 to 1.0)"""

            # 目标答案：对应的Bellman最优策略
            target_answer = f"{bellman_optimal[i]:.3f}"
            
            self.samples.append((query_text, target_answer))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]
    
    def get_task_description(self):
        """返回任务描述 - 模拟example5"""
        return """You are a rational economic agent making work/stay-home decisions during a pandemic. Think step by step about the economic trade-offs. Consider both immediate and future consequences of your decision. The last line of your response should be of the following format: 'Answer: $VALUE' where VALUE is a numerical probability between 0.0 and 1.0."""

class EconomicDataLoader:
    """经济决策数据加载器 - 模拟example5的DataLoader"""
    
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

class StandardTextGradOptimizer:
    """完全遵循example5流程的TextGrad优化器"""
    
    def __init__(self, scenario: str = "recovery_model", target_model: str = "gpt-4o-mini"):
        self.scenario = scenario
        self.config = ENHANCED_SCENARIOS[scenario]
        self.target_model = target_model
        
        # 完全按照example5设置引擎
        set_seed(12)
        self.llm_api_eval = tg.get_engine(engine_name="gpt-4o")
        self.llm_api_test = tg.get_engine(engine_name=target_model)
        tg.set_backward_engine(self.llm_api_eval, override=True)
        
        print(f"✅ TextGrad引擎设置完成 (eval: gpt-4o, test: {target_model})")
        
        # 获取Bellman baseline
        base_experiment = UnifiedExperiment(scenario)
        self.infection_probs = base_experiment.infection_probs
        self.bellman_optimal = base_experiment.run_bellman_multiperiod()
        
        # 创建数据集 - 完全按照example5划分
        all_data = EconomicDecisionDataset(self.infection_probs, self.bellman_optimal, self.config)
        
        # 划分数据集（类似example5的83/83/84）
        total_samples = len(all_data)
        train_size = int(total_samples * 0.4)  # 40% 训练
        val_size = int(total_samples * 0.3)    # 30% 验证
        test_size = total_samples - train_size - val_size  # 30% 测试
        
        self.train_set = EconomicDecisionDataset(
            self.infection_probs[:train_size], 
            self.bellman_optimal[:train_size], 
            self.config
        )
        self.val_set = EconomicDecisionDataset(
            self.infection_probs[train_size:train_size+val_size], 
            self.bellman_optimal[train_size:train_size+val_size], 
            self.config
        )
        self.test_set = EconomicDecisionDataset(
            self.infection_probs[train_size+val_size:], 
            self.bellman_optimal[train_size+val_size:], 
            self.config
        )
        
        print(f"Train/Val/Test Set Lengths: {len(self.train_set)}, {len(self.val_set)}, {len(self.test_set)}")
        
        # 创建评估函数 - 模拟example5的eval_fn
        self.eval_fn = self._create_evaluation_function()
        
        # 结果保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f"results/standard_textgrad/{scenario}_{target_model}_{timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)

    def _create_evaluation_function(self):
        """创建评估函数 - 模拟example5的eval_fn"""
        
        def economic_eval_fn(inputs=None, *args):
            """经济决策评估函数"""
            if inputs:
                prediction = inputs['prediction']
                ground_truth_answer = inputs['ground_truth_answer']
            else:
                # 处理位置参数格式
                prediction = args[2]  # response
                ground_truth_answer = args[1]  # y
            
            # 解析LLM预测
            pred_text = prediction.get_value().strip()
            
            # 解析预测概率
            try:
                # 寻找Answer: 格式
                import re
                answer_match = re.search(r'Answer:\s*(\d*\.?\d+)', pred_text)
                if answer_match:
                    pred_prob = float(answer_match.group(1))
                else:
                    # 寻找任何数字
                    numbers = re.findall(r'(\d*\.?\d+)', pred_text)
                    pred_prob = float(numbers[-1]) if numbers else 0.5
                
                # 确保在[0,1]范围内
                if pred_prob > 1:
                    pred_prob = pred_prob / 100
                pred_prob = max(0, min(1, pred_prob))
                
            except:
                pred_prob = 0.5
            
            # 解析目标答案
            try:
                target_prob = float(ground_truth_answer.get_value().strip())
            except:
                target_prob = 0.5
            
            # 计算对齐分数（类似准确率）
            alignment_score = 1 - abs(pred_prob - target_prob)
            
            return tg.Variable(
                value=str(alignment_score),
                role_description="economic alignment score"
            )
        
        return economic_eval_fn

    def run_optimization(self, num_epochs: int = 3, steps_per_epoch: int = 4) -> Dict[str, Any]:
        """运行完全标准的TextGrad优化 - 完全遵循example5"""
        
        print(f"\n🚀 开始标准TextGrad优化 - 完全遵循example5流程")
        print(f"📊 优化参数: {num_epochs} epochs, {steps_per_epoch} steps/epoch")
        print("=" * 80)
        
        # 创建数据加载器 - 完全按照example5
        train_loader = EconomicDataLoader(self.train_set, batch_size=3, shuffle=True)
        
        # 获取初始系统prompt - 完全按照example5
        STARTING_SYSTEM_PROMPT = self.train_set.get_task_description()
        print("Initial system prompt:")
        print(STARTING_SYSTEM_PROMPT)
        
        # 创建system_prompt Variable - 完全按照example5
        system_prompt = tg.Variable(STARTING_SYSTEM_PROMPT, 
                                   requires_grad=True,
                                   role_description="structured system prompt to a language model that specifies the behavior and strategies for economic decision-making")
        
        # 创建BlackboxLLM模型 - 完全按照example5
        model = tg.BlackboxLLM(self.llm_api_test, system_prompt)
        
        # 创建优化器 - 完全按照example5
        optimizer = tg.TextualGradientDescent(engine=self.llm_api_eval, parameters=[system_prompt])
        
        # 初始化结果记录 - 完全按照example5
        results = {"test_acc": [], "prompt": [], "validation_acc": []}
        
        # 评估初始性能 - 完全按照example5
        print("\n📊 Evaluating initial performance...")
        initial_test_acc = eval_dataset(self.test_set, self.eval_fn, model)
        initial_val_acc = eval_dataset(self.val_set, self.eval_fn, model)
        
        results["test_acc"].append(initial_test_acc)
        results["validation_acc"].append(initial_val_acc)
        results["prompt"].append(system_prompt.get_value())
        
        print(f"Initial test accuracy: {np.mean(initial_test_acc):.3f}")
        print(f"Initial validation accuracy: {np.mean(initial_val_acc):.3f}")
        
        # 训练循环 - 完全按照example5
        for epoch in range(num_epochs):
            print(f"\n🔄 Epoch {epoch + 1}/{num_epochs}")
            
            for steps, (batch_x, batch_y) in enumerate((pbar := tqdm(train_loader, position=0))):
                if steps >= steps_per_epoch:
                    break
                    
                pbar.set_description(f"Training step {steps}. Epoch {epoch}")
                optimizer.zero_grad()
                losses = []
                
                for (x, y) in zip(batch_x, batch_y):
                    x = tg.Variable(x, requires_grad=False, role_description="query to the language model")
                    y = tg.Variable(y, requires_grad=False, role_description="correct answer for the query")
                    response = model(x)
                    
                    try:
                        eval_output_variable = self.eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
                    except:
                        eval_output_variable = self.eval_fn([x, y, response])
                    
                    losses.append(eval_output_variable)
                
                total_loss = tg.sum(losses)
                total_loss.backward()
                optimizer.step()
                
                # 验证和回退 - 完全按照example5
                run_validation_revert(system_prompt, results, model, self.eval_fn, self.val_set)
                
                print("sys prompt: ", system_prompt)
                test_acc = eval_dataset(self.test_set, self.eval_fn, model)
                results["test_acc"].append(test_acc)
                results["prompt"].append(system_prompt.get_value())
                
                print(f"Current test accuracy: {np.mean(test_acc):.3f}")
        
        # 计算最终结果
        final_test_acc = np.mean(results["test_acc"][-1])
        initial_test_acc_mean = np.mean(results["test_acc"][0])
        improvement = final_test_acc - initial_test_acc_mean
        
        final_results = {
            "scenario": self.scenario,
            "target_model": self.target_model,
            "num_epochs": num_epochs,
            "steps_per_epoch": steps_per_epoch,
            "initial_accuracy": initial_test_acc_mean,
            "final_accuracy": final_test_acc,
            "improvement": improvement,
            "best_prompt": system_prompt.get_value(),
            "optimization_history": results,
            "framework": "Standard TextGrad (完全遵循example5)"
        }
        
        # 保存结果
        self._save_results(final_results)
        
        print(f"\n✅ 标准TextGrad优化完成!")
        print(f"📈 准确率改进: {improvement:.3f}")
        print(f"📁 结果保存至: {self.results_dir}")
        
        return final_results

    def _save_results(self, results: Dict[str, Any]) -> None:
        """保存优化结果"""
        
        # 保存JSON结果
        results_file = os.path.join(self.results_dir, "standard_textgrad_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        # 保存最优prompt
        best_prompt_file = os.path.join(self.results_dir, "optimized_prompt.txt")
        with open(best_prompt_file, 'w', encoding='utf-8') as f:
            f.write("=== 标准TextGrad优化的最佳Prompt ===\n\n")
            f.write(f"框架: 标准TextGrad (完全遵循example5)\n")
            f.write(f"目标模型: {results['target_model']}\n")
            f.write(f"场景: {results['scenario']}\n")
            f.write(f"初始准确率: {results['initial_accuracy']:.3f}\n")
            f.write(f"最终准确率: {results['final_accuracy']:.3f}\n")
            f.write(f"改进: +{results['improvement']:.3f}\n\n")
            f.write("优化后的最佳Prompt:\n")
            f.write("=" * 50 + "\n")
            f.write(results['best_prompt'])
        
        print(f"💾 标准TextGrad结果已保存")

def main():
    """主函数：运行标准TextGrad优化"""
    
    print("🎯 标准TextGrad Prompt优化器")
    print("📋 完全遵循example5流程")
    print("=" * 70)
    
    # 创建优化器
    optimizer = StandardTextGradOptimizer(
        scenario="recovery_model",
        target_model="gpt-4o-mini"
    )
    
    # 运行优化
    results = optimizer.run_optimization(num_epochs=3, steps_per_epoch=4)
    
    print(f"\n🎉 标准TextGrad优化完成!")
    print(f"📈 准确率改进: {results['improvement']:.3f}")
    print(f"📁 结果: {optimizer.results_dir}")

if __name__ == "__main__":
    main() 