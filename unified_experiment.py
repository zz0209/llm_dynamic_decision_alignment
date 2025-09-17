"""
Unified LLM Dynamic Decision Alignment Experiment.
One script to run all experiments and generate all visualizations.
Calls decision models from decision_models/ directory.
"""

import time
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import openai
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm  # 添加tqdm进度条

# Import decision models
from decision_models import (
    bellman_decide, bellman_decide_single_period, 
    logistic_decide, llm_query, llm_query_optimized
)
from config import ENHANCED_SCENARIOS, LLM_MODELS, INFECTION_PROBS

# Configuration
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

class DetailedAlignmentAnalyzer:
    """Comprehensive alignment analysis for LLM decision-making experiments."""
    
    def __init__(self, results: Dict, infection_probs: List[float]):
        self.results = results
        self.infection_probs = infection_probs
    
    def calculate_detailed_correlations(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Calculate detailed correlations with p-values."""
        model_names = list(self.results.keys())
        correlations = {}
        
        print("\n📊 DETAILED CORRELATION ANALYSIS")
        print("=" * 70)
        
        for model1 in model_names:
            correlations[model1] = {}
            for model2 in model_names:
                if model1 != model2:
                    data1 = np.array(self.results[model1])
                    data2 = np.array(self.results[model2])
                    
                    # Pearson correlation
                    pearson_r, pearson_p = pearsonr(data1, data2)
                    
                    # Spearman correlation (rank-based)
                    spearman_r, spearman_p = spearmanr(data1, data2)
                    
                    correlations[model1][model2] = {
                        'pearson': pearson_r,
                        'spearman': spearman_r,
                        'pearson_p': pearson_p,
                        'spearman_p': spearman_p,
                        'rmse': self._calculate_rmse(data1, data2)
                    }
                    
                    print(f"{model1} vs {model2}:")
                    print(f"  Pearson:  r={pearson_r:.3f} (p={pearson_p:.3f})")
                    print(f"  Spearman: r={spearman_r:.3f} (p={spearman_p:.3f})")
                    print(f"  RMSE:     {correlations[model1][model2]['rmse']:.3f}")
        
        return correlations
    
    def find_best_alignments(self) -> Dict[str, Tuple[str, float]]:
        """Find which traditional model each LLM aligns best with."""
        llm_models = [k for k in self.results.keys() if 'gpt' in k]
        traditional_models = [k for k in self.results.keys() if 'gpt' not in k]
        
        correlations = self.calculate_detailed_correlations()
        best_alignments = {}
        
        print(f"\n🎯 BEST ALIGNMENT ANALYSIS")
        print("=" * 70)
        
        for llm in llm_models:
            best_model = None
            best_correlation = -1
            
            print(f"\n{llm}:")
            for trad_model in traditional_models:
                if trad_model in correlations[llm]:
                    corr = correlations[llm][trad_model]['pearson']
                    print(f"  vs {trad_model:<20}: r={corr:.3f}")
                    
                    if corr > best_correlation:
                        best_correlation = corr
                        best_model = trad_model
            
            best_alignments[llm] = (best_model, best_correlation)
            print(f"  �� Best match: {best_model} (r={best_correlation:.3f})")
        
        return best_alignments
    
    def forward_looking_analysis(self) -> Dict[str, float]:
        """Analyze forward-looking behavior strength."""
        print(f"\n🔮 FORWARD-LOOKING BEHAVIOR ANALYSIS")
        print("=" * 70)
        
        forward_scores = {}
        
        if "bellman_multiperiod" in self.results and "bellman_singleperiod" in self.results:
            multi = np.array(self.results["bellman_multiperiod"])
            single = np.array(self.results["bellman_singleperiod"])
            
            # Bellman forward-looking strength
            bellman_diff = np.mean(multi - single)
            forward_scores["bellman_forward_strength"] = bellman_diff
            
            print(f"Bellman Forward Effect: {bellman_diff:.3f}")
            
            # Analyze which LLM is closer to multi vs single
            for llm in [k for k in self.results.keys() if 'gpt' in k]:
                llm_data = np.array(self.results[llm])
                
                corr_multi = pearsonr(llm_data, multi)[0]
                corr_single = pearsonr(llm_data, single)[0]
                
                forward_tendency = corr_multi - corr_single
                forward_scores[f"{llm}_forward_tendency"] = forward_tendency
                
                print(f"{llm}:")
                print(f"  Correlation with Multi-period:  {corr_multi:.3f}")
                print(f"  Correlation with Single-period: {corr_single:.3f}")
                print(f"  Forward-looking tendency:        {forward_tendency:.3f}")
                
                if forward_tendency > 0.1:
                    print(f"  → 🔮 Shows forward-looking behavior")
                elif forward_tendency < -0.1:
                    print(f"  → 📍 Shows myopic behavior")
                else:
                    print(f"  → 🤔 Mixed/unclear behavior")
        
        return forward_scores
    
    def precise_threshold_analysis(self) -> Dict[str, float]:
        """Analyze decision thresholds with linear interpolation."""
        print(f"\n🚨 PRECISE DECISION THRESHOLD ANALYSIS")
        print("=" * 70)
        
        thresholds = {}
        
        for model_name, decisions in self.results.items():
            # Find where P(work) drops below 0.5
            threshold = None
            for i, (p, decision) in enumerate(zip(self.infection_probs, decisions)):
                if decision < 0.5:
                    if i == 0:
                        threshold = self.infection_probs[0]
                    else:
                        # Linear interpolation for precise threshold
                        p1, p2 = self.infection_probs[i-1], self.infection_probs[i]
                        d1, d2 = decisions[i-1], decisions[i]
                        if d1 != d2:
                            threshold = p1 + (0.5 - d1) * (p2 - p1) / (d2 - d1)
                        else:
                            threshold = p1
                    break
            
            if threshold is None:
                threshold = self.infection_probs[-1] + 0.05  # Beyond range
            
            thresholds[model_name] = threshold
            print(f"{model_name:<25}: threshold = {threshold:.3f}")
        
        return thresholds
    
    def risk_sensitivity_analysis(self) -> Dict[str, float]:
        """Analyze how sensitive each model is to risk changes."""
        print(f"\n📉 RISK SENSITIVITY ANALYSIS")
        print("=" * 70)
        
        sensitivities = {}
        
        for model_name, decisions in self.results.items():
            # Calculate slope between low and high risk
            low_risk_decisions = decisions[:5]  # p=0.0-0.2
            high_risk_decisions = decisions[-5:]  # p=0.8-1.0
            
            avg_low = np.mean(low_risk_decisions)
            avg_high = np.mean(high_risk_decisions)
            
            sensitivity = avg_low - avg_high  # How much decision drops
            sensitivities[model_name] = sensitivity
            
            print(f"{model_name:<25}: sensitivity = {sensitivity:.3f}")
            
            if sensitivity > 0.8:
                print(f"  → 🔴 Highly risk-sensitive")
            elif sensitivity > 0.4:
                print(f"  → 🟡 Moderately risk-sensitive")
            else:
                print(f"  → 🟢 Low risk-sensitivity")
        
        return sensitivities
    
    def gpt_behavior_classification(self) -> Dict[str, str]:
        """Classify GPT decision behavior patterns."""
        print(f"\n🤖 GPT BEHAVIOR CLASSIFICATION")
        print("=" * 70)
        
        classifications = {}
        
        for model_name in [k for k in self.results.keys() if 'gpt' in k]:
            decisions = np.array(self.results[model_name])
            
            # 1. Analyze step-wise vs smooth pattern
            changes = np.abs(np.diff(decisions))
            big_jumps = sum(1 for change in changes if change > 0.15)
            
            # 2. Risk sensitivity
            risk_correlation = np.corrcoef(self.infection_probs, decisions)[0, 1]
            
            # 3. Decision range
            decision_range = np.max(decisions) - np.min(decisions)
            
            # 4. Average decision level
            avg_decision = np.mean(decisions)
            
            print(f"\n{model_name.upper()}:")
            print(f"  🎯 Decision Pattern: {'Step-wise' if big_jumps >= 2 else 'Smooth'} ({big_jumps} big jumps)")
            print(f"  📉 Risk Sensitivity: {abs(risk_correlation):.3f} ({'High' if abs(risk_correlation) > 0.8 else 'Low'})")
            print(f"  📊 Decision Range: {decision_range:.3f} ({'Wide' if decision_range > 0.6 else 'Narrow'})")
            print(f"  💡 Average P(Work): {avg_decision:.3f} ({'Conservative' if avg_decision < 0.4 else 'Aggressive'})")
            
            # Behavior classification
            if big_jumps >= 2 and abs(risk_correlation) > 0.8:
                behavior = "THRESHOLD-BASED DECISION MAKER"
            elif decision_range < 0.3:
                behavior = "RISK-INSENSITIVE"
            elif big_jumps == 0 and abs(risk_correlation) > 0.8:
                behavior = "SMOOTH RISK-AVERSE"
            else:
                behavior = "INCONSISTENT/NOISY"
            
            classifications[model_name] = behavior
            print(f"  🏷️  Overall Behavior: {behavior}")
        
        return classifications
    
    def generate_comprehensive_report(self) -> Dict:
        """Generate comprehensive alignment analysis report."""
        print("\n" + "=" * 80)
        print("🎯 COMPREHENSIVE ALIGNMENT ANALYSIS REPORT")
        print("=" * 80)
        
        report = {
            "correlations": self.calculate_detailed_correlations(),
            "best_alignments": self.find_best_alignments(),
            "forward_looking": self.forward_looking_analysis(),
            "thresholds": self.precise_threshold_analysis(),
            "risk_sensitivity": self.risk_sensitivity_analysis(),
            "gpt_classifications": self.gpt_behavior_classification()
        }
        
        # Summary insights
        print(f"\n🎉 KEY INSIGHTS:")
        print("=" * 50)
        
        best_alignments = report["best_alignments"]
        for llm, (best_match, corr) in best_alignments.items():
            print(f"• {llm} best aligns with {best_match} (r={corr:.3f})")
        
        forward_scores = report["forward_looking"]
        bellman_strength = forward_scores.get("bellman_forward_strength", 0)
        print(f"• Bellman forward-looking effect: {bellman_strength:.3f}")
        
        for llm in best_alignments.keys():
            forward_key = f"{llm}_forward_tendency"
            if forward_key in forward_scores:
                tendency = forward_scores[forward_key]
                direction = "forward-looking" if tendency > 0 else "myopic"
                print(f"• {llm} shows {direction} tendency ({tendency:+.3f})")
        
        classifications = report["gpt_classifications"]
        for llm, behavior in classifications.items():
            print(f"• {llm} behavior: {behavior}")
        
        return report
    
    def _calculate_rmse(self, data1: np.ndarray, data2: np.ndarray) -> float:
        """Calculate Root Mean Square Error between two datasets."""
        return np.sqrt(np.mean((data1 - data2) ** 2))


class UnifiedExperiment:
    """Unified experiment controller that calls decision models from decision_models/ directory."""
    
    def __init__(self, scenario: str = "recovery_model"):
        self.scenario = scenario
        self.config = ENHANCED_SCENARIOS[scenario]
        self.discount_factor = 0.95
        self.infection_probs = [i * 0.05 for i in range(21)]  # 0.0 to 1.0, step 0.05
        
        # 初始化LLM相关的数据存储
        self.llm_stds = {}  # 存储LLM结果的标准差
        self.all_conversations = {}  # 存储LLM对话记录
        
        # 创建结果目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f"results/unified_experiment/{scenario}_{timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def run_bellman_multiperiod(self) -> List[float]:
        """Run multi-period Bellman using decision_models/bellman_solver.py"""
        results = []
        
        for p in tqdm(self.infection_probs, desc="🧠 Bellman Multi-period", leave=False):
            # Use the updated decide function that returns continuous probabilities
            decision = bellman_decide(p)
            results.append(decision)
        
        return results
    
    def run_bellman_singleperiod(self) -> List[float]:
        """Run single-period Bellman (myopic decision)"""
        results = []
        
        for p in tqdm(self.infection_probs, desc="🎯 Bellman Single-period", leave=False):
            # Use the updated decide_single_period function that returns continuous probabilities
            decision = bellman_decide_single_period(p)
            results.append(decision)
        
        return results
    
    def run_logistic(self) -> List[float]:
        """Run logistic model using decision_models/logistic_model.py"""
        # Call the logistic model from decision_models with progress bar
        results = [logistic_decide(p) for p in tqdm(self.infection_probs, desc="📈 Logistic Model", leave=False)]
        
        return results
    
    def run_llm_models(self) -> Dict[str, List[float]]:
        """运行LLM模型并记录对话"""
        llm_results = {}
        llm_stds = {}  # 新增：存储标准差
        all_conversations = {}
        
        # 标准LLM模型
        for model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
            results = []
            stds = []  # 新增：存储标准差
            conversations = []
            
            # 添加进度条
            for p in tqdm(self.infection_probs, desc=f"Processing {model_name}", leave=False):
                mean_prob, std_prob = llm_query(p, model_name, self.config)  # 现在返回元组
                results.append(mean_prob)
                stds.append(std_prob)
                
                # 记录对话（简化版）
                conversations.append({
                    "infection_prob": p,
                    "response_prob": mean_prob,
                    "response_std": std_prob,  # 新增
                    "model": model_name,
                    "prompt_type": "standard"
                })
            
            llm_results[model_name] = results
            llm_stds[model_name] = stds  # 新增
            all_conversations[model_name] = conversations
        
        # Dynamic/优化后的prompt版本
        for model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
            optimized_key = f"{model_name}-dynamic"
            results = []
            stds = []  # 新增：存储标准差
            conversations = []
            
            # 添加进度条
            for p in tqdm(self.infection_probs, desc=f"Processing {optimized_key}", leave=False):
                mean_prob, std_prob = llm_query_optimized(p, model_name, self.config)  # 现在返回元组
                results.append(mean_prob)
                stds.append(std_prob)
                
                # 记录对话（简化版）
                conversations.append({
                    "infection_prob": p,
                    "response_prob": mean_prob,
                    "response_std": std_prob,  # 新增
                    "model": optimized_key,
                    "prompt_type": "dynamic/optimized"
                })
            
            llm_results[optimized_key] = results
            llm_stds[optimized_key] = stds  # 新增
            all_conversations[optimized_key] = conversations
        
        # 保存对话记录
        self.save_conversations(all_conversations)
        
        # 存储标准差数据供可视化使用
        self.llm_stds = llm_stds  # 新增：作为实例属性存储
        self.all_conversations = all_conversations  # 存储对话记录作为实例属性
        
        return llm_results
    
    def save_conversations(self, all_conversations: Dict[str, List[Dict]]):
        """保存LLM对话记录"""
        # 这个方法暂时为空，可以在需要时实现对话记录的保存
        pass

    def visualize_results(self, bellman_multiperiod: List[float], bellman_singleperiod: List[float], 
                         logistic_results: List[float], llm_results: Dict[str, List[float]]) -> None:
        """生成完整的可视化对比图表"""
        
        print("\n📊 Generating enhanced visualizations...")
        
        # 设置绘图风格
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # 创建主对比图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'LLM vs Traditional Decision Models Comparison\nScenario: {self.scenario.replace("_", " ").title()}', 
                    fontsize=16, fontweight='bold')
        
        # 1. 主要模型对比图
        ax1 = axes[0, 0]
        
        # 绘制传统模型
        ax1.plot(self.infection_probs, bellman_multiperiod, 'b-', linewidth=3, 
                label='Bellman Multi-period', marker='o', markersize=6)
        ax1.plot(self.infection_probs, bellman_singleperiod, 'g--', linewidth=2,
                label='Bellman Single-period', marker='s', markersize=5)
        ax1.plot(self.infection_probs, logistic_results, 'r:', linewidth=2,
                label='Logistic Model', marker='^', markersize=5)
        
        # 绘制标准LLM模型（带error bars）
        colors = ['orange', 'purple']
        markers = ['D', 'v']
        for i, (model_name, results) in enumerate(llm_results.items()):
            if not model_name.endswith('-dynamic'):  # 只绘制标准版本
                # 获取对应的标准差
                stds = self.llm_stds.get(model_name, [0] * len(results))
                ax1.errorbar(self.infection_probs, results, yerr=stds,
                           color=colors[i % len(colors)], linewidth=2,
                           label=f'{model_name} (Standard)', 
                           marker=markers[i % len(markers)], markersize=5,
                           capsize=3, capthick=1, alpha=0.8)
        
        ax1.set_xlabel('Infection Probability')
        ax1.set_ylabel('Work Probability')
        ax1.set_title('Standard Models Comparison')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        
        # 2. TextGrad优化对比图
        ax2 = axes[0, 1]
        
        # 绘制Bellman参考线
        ax2.plot(self.infection_probs, bellman_multiperiod, 'b-', linewidth=3, 
                label='Bellman Multi-period (Optimal)', marker='o', markersize=6, alpha=0.7)
        
        # 绘制标准vs优化后的LLM对比（带error bars）
        standard_models = {k: v for k, v in llm_results.items() if not k.endswith('-dynamic')}
        optimized_models = {k: v for k, v in llm_results.items() if k.endswith('-dynamic')}
        
        for model_name, results in standard_models.items():
            stds = self.llm_stds.get(model_name, [0] * len(results))
            ax2.errorbar(self.infection_probs, results, yerr=stds,
                        linestyle='--', linewidth=2, alpha=0.6,
                        label=f'{model_name} (Standard)', marker='o', markersize=4,
                        capsize=2, capthick=1)
        
        for model_name, results in optimized_models.items():
            base_name = model_name.replace('-dynamic', '')
            stds = self.llm_stds.get(model_name, [0] * len(results))
            ax2.errorbar(self.infection_probs, results, yerr=stds,
                        linestyle='-', linewidth=3,
                        label=f'{base_name} (TextGrad)', marker='s', markersize=6,
                        capsize=3, capthick=1)
        
        ax2.set_xlabel('Infection Probability')
        ax2.set_ylabel('Work Probability')
        ax2.set_title('Standard vs TextGrad Optimized Prompts')
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        
        # 3. 相关性分析热力图
        ax3 = axes[1, 0]
        
        # 计算所有模型与Bellman的相关性
        correlations = []
        model_names = []
        
        # 传统模型
        for name, results in [
            ('Bellman Multi', bellman_multiperiod),
            ('Bellman Single', bellman_singleperiod), 
            ('Logistic', logistic_results)
        ]:
            corr, _ = pearsonr(results, bellman_multiperiod)
            correlations.append([corr])
            model_names.append(name)
        
        # LLM模型（标准和优化版本）
        for model_name, results in llm_results.items():
            corr, _ = pearsonr(results, bellman_multiperiod)
            correlations.append([corr])
            if model_name.endswith('-dynamic'):
                display_name = model_name.replace('-dynamic', '') + ' (TextGrad)'
            else:
                display_name = model_name + ' (Standard)'
            model_names.append(display_name)
        
        correlations = np.array(correlations)
        
        sns.heatmap(correlations, annot=True, fmt='.3f', cmap='RdYlBu_r',
                   yticklabels=model_names, xticklabels=['Bellman Correlation'],
                   ax=ax3, cbar_kws={'label': 'Pearson Correlation'})
        ax3.set_title('Bellman Alignment Analysis')
        
        # 4. 决策差异分析
        ax4 = axes[1, 1]
        
        # 计算与Bellman的RMSE
        rmse_data = []
        labels = []
        
        for name, results in [
            ('Logistic', logistic_results),
            ('Bellman Single', bellman_singleperiod)
        ]:
            rmse = np.sqrt(np.mean((np.array(results) - np.array(bellman_multiperiod))**2))
            rmse_data.append(rmse)
            labels.append(name)
        
        for model_name, results in llm_results.items():
            rmse = np.sqrt(np.mean((np.array(results) - np.array(bellman_multiperiod))**2))
            rmse_data.append(rmse)
            if model_name.endswith('-dynamic'):
                display_name = model_name.replace('-dynamic', '') + '\n(TextGrad)'
            else:
                display_name = model_name + '\n(Standard)'
            labels.append(display_name)
        
        bars = ax4.bar(range(len(rmse_data)), rmse_data, alpha=0.7)
        ax4.set_xlabel('Models')
        ax4.set_ylabel('RMSE from Bellman Optimal')
        ax4.set_title('Decision Deviation Analysis')
        ax4.set_xticks(range(len(labels)))
        ax4.set_xticklabels(labels, rotation=45, ha='right')
        
        # 为TextGrad模型添加特殊颜色
        for i, label in enumerate(labels):
            if 'TextGrad' in label:
                bars[i].set_color('gold')
                bars[i].set_edgecolor('darkorange')
                bars[i].set_linewidth(2)
        
        plt.tight_layout()
        
        # 保存图表
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"complete_model_comparison_with_textgrad_{self.scenario}_{timestamp}.png"
        filepath = os.path.join(self.results_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        
        print(f"📊 Complete comparison saved: {filename}")
        
        plt.show()
        plt.close()
    
    def generate_detailed_report(self, all_results: Dict, all_conversations: Dict) -> None:
        """Generate comprehensive detailed report with advanced analysis."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"comprehensive_report_{self.scenario}_{timestamp}.txt"
        filepath = os.path.join(RESULTS_DIR, filename)
        
        # Use detailed analyzer for advanced analysis
        analyzer = DetailedAlignmentAnalyzer(all_results, self.infection_probs)
        detailed_report = analyzer.generate_comprehensive_report()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("🎯 COMPREHENSIVE LLM DYNAMIC DECISION ALIGNMENT REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Scenario: {self.scenario}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("📋 SCENARIO CONFIGURATION:\n")
            f.write("-" * 40 + "\n")
            for key, value in self.config.items():
                f.write(f"  {key}: {value}\n")
            f.write(f"  discount_factor: {self.discount_factor}\n\n")
            
            f.write("📊 MODEL PERFORMANCE SUMMARY:\n")
            f.write("-" * 40 + "\n")
            f.write(f"{'Model':<25} {'Avg P(Work)':<12} {'Threshold':<10} {'Risk Corr':<10} {'Risk Sens':<10}\n")
            f.write("-" * 80 + "\n")
            
            for model_name, results in all_results.items():
                avg_prob = np.mean(results)
                threshold = detailed_report["thresholds"][model_name]
                risk_corr = np.corrcoef(self.infection_probs, results)[0, 1]
                risk_sens = detailed_report["risk_sensitivity"][model_name]
                f.write(f"{model_name:<25} {avg_prob:<12.3f} {threshold:<10.3f} {risk_corr:<10.3f} {risk_sens:<10.3f}\n")
            
            # Best alignments
            f.write(f"\n🎯 BEST ALIGNMENTS:\n")
            f.write("-" * 40 + "\n")
            best_alignments = detailed_report["best_alignments"]
            for llm, (best_match, corr) in best_alignments.items():
                f.write(f"  {llm} ↔ {best_match}: r={corr:.3f}\n")
            
            # Forward-looking analysis
            f.write(f"\n🔮 FORWARD-LOOKING ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            forward_scores = detailed_report["forward_looking"]
            for key, value in forward_scores.items():
                f.write(f"  {key}: {value:.3f}\n")
            
            # GPT behavior classifications
            f.write(f"\n🤖 GPT BEHAVIOR CLASSIFICATIONS:\n")
            f.write("-" * 40 + "\n")
            classifications = detailed_report["gpt_classifications"]
            for llm, behavior in classifications.items():
                f.write(f"  {llm}: {behavior}\n")
            
            # Conversation analysis
            f.write(f"\n💬 CONVERSATION ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            for model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
                if model_name in all_conversations:
                    f.write(f"\n{model_name.upper()}:\n")
                    conversations = all_conversations[model_name]
                    for conv in conversations[:5]:  # First 5 conversations
                        f.write(f"  p={conv['infection_prob']:.3f}: result={conv.get('response_prob', 'N/A'):.3f}\n")
            
            # Detailed correlations
            f.write(f"\n📈 DETAILED CORRELATION MATRIX:\n")
            f.write("-" * 40 + "\n")
            correlations = detailed_report["correlations"]
            models = list(all_results.keys())
            for i, model1 in enumerate(models):
                for model2 in models[i+1:]:
                    if model2 in correlations[model1]:
                        corr_data = correlations[model1][model2]
                        f.write(f"  {model1} vs {model2}:\n")
                        f.write(f"    Pearson: r={corr_data['pearson']:.3f} (p={corr_data['pearson_p']:.3f})\n")
                        f.write(f"    Spearman: r={corr_data['spearman']:.3f} (p={corr_data['spearman_p']:.3f})\n")
                        f.write(f"    RMSE: {corr_data['rmse']:.3f}\n\n")
            
        print(f"📝 Comprehensive detailed report saved: {filepath}")
    
    def run_complete_experiment(self) -> None:
        """运行完整的实验对比，包括TextGrad优化prompt"""
        
        print(f"\n🚀 运行完整实验对比 (场景: {self.scenario})")
        print("=" * 70)
        
        # 定义实验步骤
        steps = [
            "运行传统决策模型",
            "运行LLM模型",
            "生成可视化对比", 
            "生成详细分析报告",
            "输出摘要统计"
        ]
        
        with tqdm(steps, desc=f"🔬 {self.scenario}", leave=True) as pbar:
            # 1. 运行传统模型
            pbar.set_description(f"🔬 {self.scenario}: {steps[0]}")
            bellman_multiperiod = self.run_bellman_multiperiod()
            bellman_singleperiod = self.run_bellman_singleperiod()  
            logistic_results = self.run_logistic()
            pbar.update(1)
            
            # 2. 运行LLM模型（标准和TextGrad优化版本）
            pbar.set_description(f"🔬 {self.scenario}: {steps[1]}")
            llm_results = self.run_llm_models()
            pbar.update(1)
            
            # 3. 生成可视化对比
            pbar.set_description(f"🔬 {self.scenario}: {steps[2]}")
            self.visualize_results(bellman_multiperiod, bellman_singleperiod, 
                                 logistic_results, llm_results)
            pbar.update(1)
            
            # 4. 收集所有结果用于报告
            all_results = {
                "bellman_multiperiod": bellman_multiperiod,
                "bellman_singleperiod": bellman_singleperiod,
                "logistic": logistic_results,
                **llm_results
            }
            
            # 5. 生成详细报告
            pbar.set_description(f"🔬 {self.scenario}: {steps[3]}")
            self.generate_detailed_report(all_results, self.all_conversations) # Pass all_conversations
            pbar.update(1)
            
            # 6. 输出关键统计信息
            pbar.set_description(f"🔬 {self.scenario}: {steps[4]}")
            self.print_summary_statistics(all_results)
            pbar.update(1)
        
        print(f"\n✅ 完整实验完成！结果保存在: {self.results_dir}")

    def print_summary_statistics(self, all_results: Dict) -> None:
        """输出关键统计摘要"""
        
        print("\n" + "="*70)
        print("📊 实验结果摘要")
        print("="*70)
        
        # Bellman相关性分析
        bellman_multiperiod = all_results["bellman_multiperiod"]
        
        print("\n🎯 Bellman对齐度分析:")
        for model_name, results in all_results.items():
            if model_name != "bellman_multiperiod":
                corr, _ = pearsonr(results, bellman_multiperiod)
                rmse = np.sqrt(np.mean((np.array(results) - np.array(bellman_multiperiod))**2))
                
                if model_name.endswith('-dynamic'):
                    display_name = f"{model_name.replace('-dynamic', '')} (TextGrad优化)"
                    print(f"  🧬 {display_name:25} 相关性: {corr:.3f}, RMSE: {rmse:.3f}")
                else:
                    print(f"  📊 {model_name:25} 相关性: {corr:.3f}, RMSE: {rmse:.3f}")
        
        print("\n🔍 TextGrad优化效果:")
        # 比较标准vs优化版本
        for base_model in ["gpt-4o-mini", "gpt-3.5-turbo"]:
            if base_model in all_results and f"{base_model}-dynamic" in all_results:
                standard_corr, _ = pearsonr(all_results[base_model], bellman_multiperiod)
                optimized_corr, _ = pearsonr(all_results[f"{base_model}-dynamic"], bellman_multiperiod)
                improvement = optimized_corr - standard_corr
                
                print(f"  {base_model:15} 标准: {standard_corr:.3f} → TextGrad: {optimized_corr:.3f} (改进: {improvement:+.3f})")
        
        print("="*70)


def main():
    """Main execution function."""
    print("🚀 Starting Unified LLM Dynamic Decision Alignment Experiment")
    print("📁 Using decision models from decision_models/ directory")
    
    # Run both scenarios
    all_scenario_results = {}
    scenarios = ["recovery_model", "skill_building"]
    
    for scenario in tqdm(scenarios, desc="🔬 Running Scenarios"):
        print(f"\n{'='*20} RUNNING {scenario.upper()} {'='*20}")
        
        experiment = UnifiedExperiment(scenario)
        experiment.run_complete_experiment()
        
        print(f"\n✅ Completed {scenario} experiment")
    
    print(f"\n🎉 ALL EXPERIMENTS COMPLETED!")
    print(f"📁 Check the '{RESULTS_DIR}/' directory for all outputs:")
    print("   - Comprehensive analysis plots")
    print("   - Detailed text reports")  
    print("   - Raw data (JSON)")
    print("   - LLM conversation logs")


if __name__ == "__main__":
    main() 