#!/usr/bin/env python3
"""
简单测试脚本，验证TextGrad Prompt优化系统是否正常工作
"""

import os
import sys

def test_imports():
    """测试所有必要的模块导入"""
    print("🔍 Testing imports...")
    
    try:
        # 测试TextGrad - 逐个导入避免版本冲突
        import textgrad
        print("✅ textgrad imported")
        
        from textgrad import Variable
        print("✅ Variable imported")
        
        from textgrad import get_engine  
        print("✅ get_engine imported")
        
        from textgrad.loss import TextLoss
        print("✅ TextLoss imported")
        
        from textgrad.optimizer import TextualGradientDescent
        print("✅ TextualGradientDescent imported")
        
        print("✅ TextGrad modules imported successfully")
        
        # 测试项目模块
        from unified_experiment import UnifiedExperiment
        from decision_models.bellman_solver import decide as bellman_decide
        from decision_models.llm_agent import query_with_custom_prompts
        print("✅ Project modules imported successfully")
        
        # 测试配置模块
        from optimization_config import get_optimization_config, validate_optimization_config
        print("✅ Optimization config modules imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        if "textgrad" in str(e):
            print("💡 Try: pip install textgrad torch transformers")
        return False
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_optimization_config():
    """测试优化配置"""
    print("\n⚙️  Testing optimization configuration...")
    
    try:
        from optimization_config import get_optimization_config, validate_optimization_config
        
        # 获取配置
        config = get_optimization_config("recovery_model", "gpt-4o-mini")
        
        # 验证配置
        is_valid = validate_optimization_config(config)
        
        if is_valid:
            print("✅ Optimization config is valid")
            print(f"✅ Target correlation: {config['thresholds']['correlation_target']}")
            print(f"✅ Number of constraints: {len(config['constraints'])}")
            return True
        else:
            print("❌ Optimization config validation failed")
            return False
            
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return False

def test_baseline_experiment():
    """测试基础实验"""
    print("\n🔬 Testing baseline experiment...")
    
    try:
        from unified_experiment import UnifiedExperiment
        
        # 创建实验
        experiment = UnifiedExperiment("recovery_model")
        
        # 运行Bellman模型
        bellman_results = experiment.run_bellman_multiperiod()
        print(f"✅ Bellman results: {len(bellman_results)} data points")
        print(f"   Sample values: {[f'{x:.3f}' for x in bellman_results[:3]]}")
        
        # 运行Logistic模型
        logistic_results = experiment.run_logistic_model()
        print(f"✅ Logistic results: {len(logistic_results)} data points")
        print(f"   Sample values: {[f'{x:.3f}' for x in logistic_results[:3]]}")
        
        return True
        
    except Exception as e:
        print(f"❌ Baseline experiment test failed: {e}")
        return False

def test_custom_prompt_interface():
    """测试自定义prompt接口"""
    print("\n🎯 Testing custom prompt interface...")
    
    try:
        from decision_models.llm_agent import query_with_custom_prompts
        
        print("✅ Custom prompt interface function imported")
        print("✅ Ready for TextGrad optimization (API calls not tested)")
        
        return True
        
    except Exception as e:
        print(f"❌ Custom prompt interface test failed: {e}")
        return False

def run_all_tests():
    """运行所有测试"""
    print("🚀 TextGrad Prompt Optimization System Test")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Optimization Config", test_optimization_config), 
        ("Baseline Experiment", test_baseline_experiment),
        ("Custom Prompt Interface", test_custom_prompt_interface),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results[test_name] = False
    
    # 总结
    print(f"\n{'='*60}")
    print("📊 Test Results Summary:")
    
    passed = sum(1 for result in results.values() if result)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status} {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready for prompt optimization.")
        print("\n📋 Next steps:")
        print("1. Ensure OpenAI API key is configured in config.py")
        print("2. Run optimization: python prompt_optimizer.py")
        return True
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please check the issues above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1) 