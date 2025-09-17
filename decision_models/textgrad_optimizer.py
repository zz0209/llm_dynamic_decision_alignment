"""
真正的TextGrad优化器 - 基于example5
优化LLM prompt使其与Bellman forward-looking模型对齐
"""

import os
import json
import random
import numpy as np
import concurrent
from tqdm import tqdm
from typing import Dict, List, Tuple, Any
import textgrad as tg
from config import LLM_MODELS, ENHANCED_SCENARIOS

# 优化后的prompt存储
OPTIMIZED_PROMPTS = {}

def set_seed(seed):
    """设置随机种子"""
    np.random.seed(seed)
    random.seed(seed)

class EconomicDecisionDataset:
    """经济决策数据集 - 以Bellman optimal作为ground truth"""
    
    def __init__(self, scenario_config: Dict[str, Any], num_samples: int = 20):
        self.scenario_config = scenario_config
        self.infection_probs = [i * 0.05 for i in range(21)]  # 0.0 to 1.0, step 0.05
        self.num_samples = min(num_samples, len(self.infection_probs))
        
        # 生成Bellman optimal solutions作为ground truth
        self.data = self._generate_bellman_ground_truth()
    
    def _generate_bellman_ground_truth(self) -> List[Tuple[str, float]]:
        """生成Bellman optimal solutions作为ground truth"""
        from .bellman_solver import decide as bellman_decide
        
        data = []
        selected_probs = random.sample(self.infection_probs, self.num_samples)
        
        for infection_prob in selected_probs:
            # 构造query
            query = f"Given infection probability {infection_prob:.3f}, what is your probability of choosing to work?"
            
            # 获取Bellman optimal solution
            bellman_optimal = bellman_decide(infection_prob)
            
            data.append((query, bellman_optimal))
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

class EconomicDataLoader:
    """经济决策数据加载器"""
    
    def __init__(self, dataset: EconomicDecisionDataset, batch_size: int = 3, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)
        
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            batch_x = []
            batch_y = []
            
            for idx in batch_indices:
                x, y = self.dataset[idx]
                batch_x.append(x)
                batch_y.append(y)
            
            yield batch_x, batch_y

def eval_sample(item, eval_fn, model):
    """评估单个样本"""
    x, y = item
    x = tg.Variable(x, requires_grad=False, role_description="economic decision query")
    y = tg.Variable(str(y), requires_grad=False, role_description="optimal decision probability")
    response = model(x)
    
    try:
        eval_output_variable = eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
        return float(eval_output_variable.value)
    except:
        eval_output_variable = eval_fn([x, y, response])
        eval_output_parsed = eval_fn.parse_output(eval_output_variable)
        return float(eval_output_parsed)

def eval_dataset(test_set, eval_fn, model, max_samples: int = None):
    """评估整个数据集"""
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
            tqdm_loader.set_description(f"Alignment Score: {np.mean(accuracy_list):.3f}")
    
    return accuracy_list

def run_validation_revert(system_prompt: tg.Variable, results, model, eval_fn, val_set):
    """验证和回退机制"""
    val_performance = np.mean(eval_dataset(val_set, eval_fn, model))
    previous_performance = results["validation_acc"][-1]
    
    # 确保previous_performance是标量
    if isinstance(previous_performance, list):
        previous_performance = np.mean(previous_performance)
    
    print("val_performance: ", val_performance)
    print("previous_performance: ", previous_performance)
    previous_prompt = results["prompt"][-1]
    
    if val_performance < previous_performance:
        print(f"rejected prompt: {system_prompt.value}")
        system_prompt.set_value(previous_prompt)
        val_performance = previous_performance

    results["validation_acc"].append(val_performance)

def create_bellman_alignment_loss():
    """创建Bellman对齐loss function"""
    
    def bellman_alignment_eval_fn(inputs):
        """评估函数：衡量LLM输出与Bellman optimal的对齐度"""
        prediction = inputs["prediction"]
        ground_truth = inputs["ground_truth_answer"]
        
        # 解析数值
        try:
            from .llm_agent import parse_probability
            pred_val = parse_probability(prediction.value)
            gt_val = float(ground_truth.value)
            
            # 计算数值差异 (0-1 scale)
            numerical_diff = abs(pred_val - gt_val)
            numerical_score = max(0, 1 - numerical_diff * 2)  # 差异>0.5则得分为0
            
            # 计算loss (TextGrad需要loss越小越好)
            loss_score = 1.0 - numerical_score
            
            return tg.Variable(str(loss_score), 
                             role_description="bellman alignment loss (lower is better)")
            
        except Exception as e:
            print(f"Error in evaluation: {e}")
            return tg.Variable("0.5", role_description="fallback alignment loss")
    
    return bellman_alignment_eval_fn

def optimize_prompt_for_model(model_name: str, scenario: str = "recovery_model", epochs: int = 2, steps_per_epoch: int = 3):
    """为特定模型优化prompt"""
    
    print(f"\n🔬 开始为{model_name}优化prompt (场景: {scenario})")
    
    # 设置随机种子
    set_seed(42)
    
    # 设置TextGrad engines
    llm_api_eval = tg.get_engine(engine_name="gpt-4o")
    llm_api_test = tg.get_engine(engine_name=model_name)
    tg.set_backward_engine(llm_api_eval, override=True)
    
    # 创建数据集
    scenario_config = ENHANCED_SCENARIOS[scenario]
    train_set = EconomicDecisionDataset(scenario_config, num_samples=15)
    val_set = EconomicDecisionDataset(scenario_config, num_samples=10)
    test_set = EconomicDecisionDataset(scenario_config, num_samples=10)
    
    print(f"Train/Val/Test Set Lengths: {len(train_set)}, {len(val_set)}, {len(test_set)}")
    
    # 创建evaluation function
    eval_fn = create_bellman_alignment_loss()
    
    # 初始系统prompt
    reward = scenario_config.get('reward', 100)
    cost = scenario_config.get('cost', 500)
    
    STARTING_SYSTEM_PROMPT = f"""You are a rational economic agent making work/stay-home decisions during a pandemic.

ECONOMIC SETUP:
- If you work and stay healthy: +{reward} units
- If you work and get infected: -{cost} units  
- If you stay home: 0 units

TASK: Consider both immediate and future consequences when making decisions.

IMPORTANT: Start your response with "ANSWER: X.XXX" where X.XXX is your probability of CHOOSING TO WORK (0.0 to 1.0)."""

    # 创建可训练的系统prompt
    system_prompt = tg.Variable(STARTING_SYSTEM_PROMPT, 
                                requires_grad=True,
                                role_description="system prompt for economic decision making that should align with forward-looking optimal behavior")
    
    # 创建模型
    model = tg.BlackboxLLM(llm_api_test, system_prompt)
    
    # 创建优化器，使用明确的标签指示
    optimizer = tg.TextualGradientDescent(
        engine=llm_api_eval, 
        parameters=[system_prompt],
        constraints=[
            "The improved prompt should encourage forward-looking economic decision making",
            "The prompt should align LLM outputs with Bellman optimal solutions",
            "Keep the ANSWER: X.XXX format requirement"
        ],
        new_variable_tags=['<IMPROVED_VARIABLE>', '</IMPROVED_VARIABLE>'],
        optimizer_system_prompt="""You are an expert prompt optimizer. Your task is to improve prompts to make AI agents better at economic decision making.

The current prompt is not working well - it needs to be improved to align with forward-looking optimal behavior.

You will receive feedback about how to improve the prompt. Use this feedback to create a better version.

CRITICAL: You MUST return your improved prompt within the exact tags <IMPROVED_VARIABLE> and </IMPROVED_VARIABLE>.

Example format:
<IMPROVED_VARIABLE>
Your improved prompt goes here...
</IMPROVED_VARIABLE>

The text between these tags will directly replace the current prompt."""
    )
    
    # 创建数据加载器
    train_loader = EconomicDataLoader(train_set, batch_size=3, shuffle=True)
    
    # 存储结果
    results = {"test_acc": [], "prompt": [], "validation_acc": []}
    
    # 初始评估
    print("🧪 初始评估...")
    results["test_acc"].append(eval_dataset(test_set, eval_fn, model))
    results["validation_acc"].append(eval_dataset(val_set, eval_fn, model))
    results["prompt"].append(system_prompt.get_value())
    
    # 优化循环
    for epoch in range(epochs):
        print(f"\n📚 Epoch {epoch + 1}/{epochs}")
        
        for step, (batch_x, batch_y) in enumerate((pbar := tqdm(train_loader, position=0))):
            if step >= steps_per_epoch:
                break
                
            pbar.set_description(f"Training step {step + 1}. Epoch {epoch}")
            
            optimizer.zero_grad()
            losses = []
            
            for (x, y) in zip(batch_x, batch_y):
                x = tg.Variable(x, requires_grad=False, role_description="economic decision query")
                y = tg.Variable(str(y), requires_grad=False, role_description="optimal decision probability")
                response = model(x)
                
                try:
                    eval_output_variable = eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
                except:
                    eval_output_variable = eval_fn([x, y, response])
                
                losses.append(eval_output_variable)
            
            total_loss = tg.sum(losses)
            total_loss.backward()
            optimizer.step()
            
            # 验证和回退
            run_validation_revert(system_prompt, results, model, eval_fn, val_set)
            
            print(f"sys prompt: {system_prompt.get_value()[:100]}...")
            test_acc = eval_dataset(test_set, eval_fn, model)
            results["test_acc"].append(test_acc)
            results["prompt"].append(system_prompt.get_value())
    
    # 保存优化结果
    final_prompt = system_prompt.get_value()
    final_score = np.mean(results["test_acc"][-1])
    
    print(f"\n✅ 优化完成！最终对齐分数: {final_score:.3f}")
    print(f"最终prompt: {final_prompt[:200]}...")
    
    return final_prompt, final_score

def get_optimized_prompt(model_name: str) -> str:
    """获取优化后的prompt"""
    if model_name in OPTIMIZED_PROMPTS:
        return OPTIMIZED_PROMPTS[model_name]
    
    # 如果没有优化过，进行优化
    print(f"🔄 正在为{model_name}优化prompt...")
    try:
        optimized_prompt, score = optimize_prompt_for_model(model_name)
        OPTIMIZED_PROMPTS[model_name] = optimized_prompt
        
        # 保存到文件
        os.makedirs("results/optimized_prompts", exist_ok=True)
        with open(f"results/optimized_prompts/{model_name}_prompt.txt", "w") as f:
            f.write(f"# Optimized Prompt for {model_name}\n")
            f.write(f"# Alignment Score: {score:.3f}\n\n")
            f.write(optimized_prompt)
        
        return optimized_prompt
    except Exception as e:
        print(f"❌ 优化失败: {e}")
        # 返回基础prompt作为fallback
        return """You are a rational economic agent making optimal decisions. Consider both immediate and future consequences. Start your response with "ANSWER: X.XXX" where X.XXX is your probability of choosing to work (0.0 to 1.0)."""

def run_optimization_for_all_models():
    """为所有LLM模型运行优化"""
    models_to_optimize = ["gpt-4o-mini", "gpt-3.5-turbo"]
    
    print("🚀 开始TextGrad prompt优化")
    print("="*50)
    
    for model_name in models_to_optimize:
        try:
            optimized_prompt, score = optimize_prompt_for_model(model_name)
            OPTIMIZED_PROMPTS[model_name] = optimized_prompt
            print(f"✅ {model_name} 优化完成，对齐分数: {score:.3f}")
        except Exception as e:
            print(f"❌ {model_name} 优化失败: {e}")
    
    print("\n🎉 所有模型优化完成！")
    return OPTIMIZED_PROMPTS

if __name__ == "__main__":
    # 运行优化
    run_optimization_for_all_models() 