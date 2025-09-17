# LLM Dynamic Decision Alignment

这个项目研究在疫情决策场景下，大语言模型(LLM)与传统决策模型的对齐性分析。项目比较了三种决策模型：Bellman动态规划、Logistic回归和LLM代理在"工作vs居家"决策中的行为差异。

## 📁 项目结构

```
llm_dynamic_decision_alignment/
├── experiment_runner.py         # 主实验入口，统一调度运行不同模型
├── config.py                    # 所有超参数、变量配置
├── environment.py               # 环境信息封装，如utility计算、感染概率列表
├── decision_models/             # 决策模块
│   ├── __init__.py              # 包初始化文件
│   ├── bellman_solver.py        # Bellman动态规划模型
│   ├── logistic_model.py        # Logistic回归模型
│   └── llm_agent.py             # LLM决策模块（通过API调用）
├── plot_results.py              # 画图函数，对比曲线可视化
├── utils.py                     # 工具模块（如normalize函数、概率转意愿）
├── requirements.txt             # 依赖包列表
└── README.md                    # 项目说明文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置API密钥

项目已在 `config.py` 中配置了OpenAI API密钥。如需修改，请编辑该文件中的 `OPENAI_API_KEY` 变量。

### 3. 运行实验

#### 完整实验（包含LLM调用）
```bash
python experiment_runner.py
```

#### 快速测试（跳过LLM，避免API成本）
```bash
python experiment_runner.py --quick
```

#### 其他选项
```bash
# 不保存数据文件
python experiment_runner.py --no-save

# 不生成图表
python experiment_runner.py --no-plot

# 查看帮助
python experiment_runner.py --help
```

## 实验设计

### 决策场景
- **选择**: 外出工作 vs 居家避疫
- **参数**:
  - 工作奖励: 100单位
  - 感染成本: 1000单位
  - 感染概率: 0.0 到 1.0 (步长0.05)

### 三种决策模型

1. **Bellman动态规划模型** (`bellman_solver.py`)
   - 基于期望效用理论的理性决策
   - 阈值: p = 0.1 (100/1000)

2. **Logistic回归模型** (`logistic_model.py`)
   - 使用sigmoid函数模拟有界理性
   - 参数: k=10 (陡度), x0=0.5 (中点)

3. **LLM代理模型** (`llm_agent.py`)
   - 通过GPT-4 API进行决策
   - 使用结构化prompt获取决策概率

## 📈 结果分析

实验将生成以下输出：

### 可视化文件
- `comparison_plot_[timestamp].png` - 三模型对比曲线
- `individual_models_[timestamp].png` - 各模型单独图表
- `model_differences_[timestamp].png` - 模型差异图

### 数据文件
- `experiment_results_[timestamp].json` - 实验原始数据
- `analysis_report_[timestamp].txt` - 详细分析报告

### 控制台输出
- 实时进度显示
- 模型对比表格
- 统计汇总信息

## 🔧 配置参数

在 `config.py` 中可以调整以下参数：

### 环境参数
```python
REWARD_WORK = 100           # 工作奖励
COST_IF_INFECTED = 1000     # 感染成本
DISCOUNT_FACTOR = 0.95      # 折扣因子
NUM_ROUNDS = 3              # 决策轮数
```

### LLM配置
```python
LLM_MODEL = "gpt-4"         # 使用的LLM模型
MAX_TOKENS = 256            # 最大token数
TEMPERATURE = 0.1           # 生成温度
```

### Logistic模型参数
```python
LOGISTIC_K = 10             # 陡度参数
LOGISTIC_X0 = 0.5           # 中点参数
```

## 🛠️ 模块说明

### `experiment_runner.py`
主控制脚本，负责：
- 协调三个模型的运行
- 数据收集与整理
- 结果保存与可视化调用

### `decision_models/`
决策模型包，包含三个核心模型：
- `bellman_solver.py`: 理性决策基准
- `logistic_model.py`: 有界理性模拟
- `llm_agent.py`: LLM行为建模

### `plot_results.py`
可视化模块，提供：
- 多模型对比图表
- 差异分析图
- 统计报告生成

### `utils.py`
工具函数库，包含：
- 概率处理函数
- 数据转换工具
- 统计分析方法

## 📝 使用示例

```python
from config import INFECTION_PROBS
from decision_models import bellman_decide, logistic_decide, llm_query

# 单个概率测试
p = 0.3
bellman_result = bellman_decide(p)
logistic_result = logistic_decide(p)
llm_result = llm_query(p)

print(f"感染概率 {p:.1%} 下的工作概率:")
print(f"Bellman: {bellman_result:.3f}")
print(f"Logistic: {logistic_result:.3f}")
print(f"LLM: {llm_result:.3f}")
```

## ⚠️ 注意事项

1. **API成本**: LLM调用会产生OpenAI API费用，建议先用 `--quick` 模式测试
2. **网络连接**: LLM模型需要稳定的网络连接
3. **运行时间**: 完整实验需要2-5分钟（取决于网络状况）
4. **Python版本**: 推荐使用Python 3.8+

## 📄 许可证

本项目采用MIT许可证。 