#!/usr/bin/env python3
"""
Run all tests
运行所有测试
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 60)
print("Control Learning - Basic Control Tests")
print("=" * 60)

# 导入并运行测试
try:
    from tests.test_pid import test_pid_second_order, test_pid_pendulum
    from tests.test_lqr import test_lqr_pendulum, test_lqr_on_nonlinear_pendulum
    
    # PID 测试
    print("\n[1/4] Testing PID on Second-Order System...")
    test_pid_second_order()
    
    print("\n[2/4] Testing PID on Pendulum Cart Position...")
    test_pid_pendulum()
    
    # LQR 测试
    print("\n[3/4] Testing LQR on Linearized Pendulum...")
    test_lqr_pendulum()
    
    print("\n[4/4] Testing LQR on Nonlinear Pendulum...")
    test_lqr_on_nonlinear_pendulum()
    
    print("\n" + "=" * 60)
    print("All tests passed successfully!")
    print("=" * 60)
    
except Exception as e:
    print(f"\nTest failed with error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
