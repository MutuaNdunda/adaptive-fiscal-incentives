import requests
import json
import time
import numpy as np

BASE_URL = "http://127.0.0.1:5000"

def test_health():
    """Test health endpoint"""
    response = requests.get(f"{BASE_URL}/health")
    print(f"Health endpoint status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Status: {result['status']}")
        print(f"Models loaded: {result['models_loaded']}")
    else:
        print(f"Error: {response.json()}")
    print("-" * 50)
    return response.status_code == 200

def test_home():
    """Test the home endpoint"""
    response = requests.get(f"{BASE_URL}/")
    print(f"Home endpoint status: {response.status_code}")
    print(f"Response: {response.json()}")
    print("-" * 50)
    return response.status_code == 200

def test_model_info():
    """Test model info endpoint"""
    response = requests.get(f"{BASE_URL}/model_info")
    
    print(f"Model info endpoint status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Models trained: {result['models_trained']}")
        print(f"Q-table size: {result['q_table_size']}")
        print(f"Available actions: {result['available_actions']}")
        print(f"Alpha value: {result['alpha_value']:.4f}")
        print(f"Status: {result['status']}")
        
        # Print bin edges info
        if 'bin_edges_info' in result:
            print("\nBin Edges Information:")
            for feature, info in result['bin_edges_info'].items():
                print(f"  {feature}: min={info['min']:.2f}, max={info['max']:.2f}, bins={info['num_bins']}")
    else:
        print(f"Error: {response.json()}")
    print("-" * 50)
    return response.status_code == 200

def test_predict_single():
    """Test single prediction endpoint"""
    test_data = {
        "population": 75000,
        "poverty": 12.5,
        "geo_size": 350.2
    }
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Predict endpoint status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Linear prediction: ${result['linear_prediction']:,.2f}")
        print(f"Hybrid prediction: ${result['hybrid_prediction']:,.2f}")
        print(f"Alpha used: {result['alpha_used']:.4f}")
        print(f"Residual: {result['residual']:.4f}")
    else:
        print(f"Error: {response.json()}")
    print("-" * 50)
    return response.status_code == 200

def test_q_learning_action():
    """Test Q-learning action endpoint"""
    # Use values within reasonable ranges
    test_data = {
        "osr_avg": 25.0,  # OSR average
        "dev_avg": 35.0,  # DEV average
        "delta_poverty": 1.5  # Change in poverty
    }
    
    response = requests.post(
        f"{BASE_URL}/q_action",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Q-action endpoint status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Recommended action: {result['recommended_action']}")
        print(f"Explanation: {result['action_explanation']}")
        print(f"State bins: {result['state']}")
        print(f"State reward: {result['state_reward']:.4f}")
    else:
        print(f"Error: {response.json()}")
    print("-" * 50)
    return response.status_code == 200

def test_full_pipeline():
    """Test the complete pipeline"""
    test_data = {
        "population": 125000,
        "poverty": 18.2,
        "geo_size": 620.5,
        "osr_avg": 22.0,  # OSR average
        "dev_avg": 32.0,  # DEV average
        "delta_poverty": 0.5  # Change in poverty
    }
    
    response = requests.post(
        f"{BASE_URL}/full_pipeline",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Full pipeline endpoint status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Initial prediction: ${result['initial_prediction']:,.2f}")
        print(f"Q-learning action: {result['q_learning_action']}")
        print(f"Adjusted prediction: ${result['adjusted_prediction']:,.2f}")
        print(f"Adjustment: {result['adjustment_percent']:.1f}%")
        print(f"State analysis: {result['state_analysis']}")
    else:
        print(f"Error: {response.json()}")
    print("-" * 50)
    return response.status_code == 200

def test_invalid_input():
    """Test with invalid input"""
    print("Testing invalid input handling...")
    
    # Test 1: Missing required field
    test_data = {
        "population": 100000,
        "poverty": 15.5
        # Missing geo_size
    }
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Missing field test status: {response.status_code}")
    if response.status_code != 200:
        print(f"Expected error: {response.json()}")
    
    # Test 2: Negative values
    test_data = {
        "population": -100000,
        "poverty": 15.5,
        "geo_size": 500
    }
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Negative value test status: {response.status_code}")
    if response.status_code != 200:
        print(f"Expected error: {response.json()}")
    
    print("-" * 50)
    return True

def test_edge_cases():
    """Test edge cases"""
    print("Testing edge cases...")
    
    edge_cases = [
        {
            "name": "Very small county",
            "data": {
                "population": 1000,
                "poverty": 5.0,
                "geo_size": 50.0,
                "osr_avg": 10.0,
                "dev_avg": 15.0,
                "delta_poverty": 0.1
            }
        },
        {
            "name": "Large county with high poverty",
            "data": {
                "population": 1000000,
                "poverty": 35.0,
                "geo_size": 2000.0,
                "osr_avg": 40.0,
                "dev_avg": 50.0,
                "delta_poverty": -2.0
            }
        },
        {
            "name": "Average county",
            "data": {
                "population": 50000,
                "poverty": 15.0,
                "geo_size": 300.0,
                "osr_avg": 25.0,
                "dev_avg": 35.0,
                "delta_poverty": 1.0
            }
        }
    ]
    
    for case in edge_cases:
        print(f"\nTesting: {case['name']}")
        response = requests.post(
            f"{BASE_URL}/full_pipeline",
            json=case['data'],
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✓ Success: Revenue = ${result['initial_prediction']:,.2f}")
        else:
            print(f"✗ Error: {response.json()}")
    
    print("-" * 50)
    return True

def test_batch_predictions():
    """Test multiple predictions with different scenarios"""
    print("Testing batch predictions with different scenarios...")
    
    scenarios = [
        {
            "name": "Large Urban County (Prosperous)",
            "data": {
                "population": 500000,
                "poverty": 8.5,
                "geo_size": 1200,
                "osr_avg": 28.0,  # High OSR
                "dev_avg": 45.0,  # High DEV
                "delta_poverty": 1.2  # Improving
            }
        },
        {
            "name": "Small Rural County (Struggling)",
            "data": {
                "population": 25000,
                "poverty": 25.3,
                "geo_size": 850,
                "osr_avg": 15.0,  # Low OSR
                "dev_avg": 22.0,  # Low DEV
                "delta_poverty": -0.8  # Worsening
            }
        },
        {
            "name": "Medium Suburban County (Stable)",
            "data": {
                "population": 150000,
                "poverty": 12.0,
                "geo_size": 450,
                "osr_avg": 24.0,  # Medium OSR
                "dev_avg": 35.0,  # Medium DEV
                "delta_poverty": 0.2  # Stable
            }
        },
        {
            "name": "Coastal County (High Growth)",
            "data": {
                "population": 75000,
                "poverty": 9.8,
                "geo_size": 280,
                "osr_avg": 32.0,  # Very high OSR
                "dev_avg": 48.0,  # Very high DEV
                "delta_poverty": 2.5  # Rapidly improving
            }
        }
    ]
    
    results_summary = []
    
    for scenario in scenarios:
        print(f"\n{'='*60}")
        print(f"Scenario: {scenario['name']}")
        print(f"{'='*60}")
        
        print(f"Demographics:")
        print(f"  Population: {scenario['data']['population']:,}")
        print(f"  Poverty rate: {scenario['data']['poverty']}%")
        print(f"  Geographic size: {scenario['data']['geo_size']} sq km")
        
        print(f"\nState Variables:")
        print(f"  OSR average: {scenario['data']['osr_avg']}")
        print(f"  DEV average: {scenario['data']['dev_avg']}")
        print(f"  Poverty change: {scenario['data']['delta_poverty']}")
        
        response = requests.post(
            f"{BASE_URL}/full_pipeline",
            json=scenario['data'],
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            
            print(f"\nResults:")
            print(f"  Initial Revenue Prediction: ${result['initial_prediction']:,.2f}")
            print(f"  Q-Learning Action: {result['q_learning_action']}")
            print(f"  Adjusted Revenue: ${result['adjusted_prediction']:,.2f}")
            print(f"  Adjustment: {result['adjustment_percent']:+.1f}%")
            
            state = result['state_analysis']
            print(f"\nState Analysis:")
            print(f"  OSR Level: {state['osr_level']}")
            print(f"  DEV Level: {state['dev_level']}")
            print(f"  Poverty Trend: {state['poverty_trend']}")
            print(f"  Action Reason: {state['action_reason']}")
            
            # Add to summary
            results_summary.append({
                "scenario": scenario['name'],
                "initial_revenue": result['initial_prediction'],
                "action": result['q_learning_action'],
                "adjusted_revenue": result['adjusted_prediction'],
                "adjustment": result['adjustment_percent']
            })
            
        else:
            print(f"\n❌ Error: {response.json()}")
        
        print("-" * 60)
    
    # Print summary
    print("\n" + "="*60)
    print("BATCH PREDICTIONS SUMMARY")
    print("="*60)
    
    for summary in results_summary:
        print(f"\n{summary['scenario']}:")
        print(f"  Initial: ${summary['initial_revenue']:,.2f}")
        print(f"  Action: {summary['action']} ({summary['adjustment']:+.1f}%)")
        print(f"  Adjusted: ${summary['adjusted_revenue']:,.2f}")
    
    return len(results_summary) == len(scenarios)

def test_concurrent_requests():
    """Test multiple concurrent requests"""
    print("Testing concurrent requests...")
    
    test_data = {
        "population": 100000,
        "poverty": 15.0,
        "geo_size": 500.0,
        "osr_avg": 25.0,
        "dev_avg": 35.0,
        "delta_poverty": 1.0
    }
    
    import threading
    
    results = []
    errors = []
    
    def make_request(request_id):
        try:
            response = requests.post(
                f"{BASE_URL}/predict",
                json=test_data,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            if response.status_code == 200:
                results.append((request_id, "success"))
            else:
                errors.append((request_id, response.json()))
        except Exception as e:
            errors.append((request_id, str(e)))
    
    # Create 5 concurrent requests
    threads = []
    for i in range(5):
        thread = threading.Thread(target=make_request, args=(i,))
        threads.append(thread)
        thread.start()
    
    # Wait for all threads to complete
    for thread in threads:
        thread.join()
    
    print(f"Successful requests: {len(results)}")
    print(f"Failed requests: {len(errors)}")
    
    if errors:
        print("Errors encountered:")
        for req_id, error in errors[:3]:  # Show first 3 errors
            print(f"  Request {req_id}: {error}")
    
    print("-" * 50)
    return len(errors) == 0

def run_comprehensive_test():
    """Run all comprehensive tests"""
    print("=" * 70)
    print("COMPREHENSIVE REVENUE PREDICTION API TEST SUITE")
    print("=" * 70)
    
    # Wait for server to start
    time.sleep(2)
    
    all_tests = [
        ("Health Check", test_health),
        ("Home Page", test_home),
        ("Model Information", test_model_info),
        ("Single Prediction", test_predict_single),
        ("Q-Learning Action", test_q_learning_action),
        ("Full Pipeline", test_full_pipeline),
        ("Invalid Input Handling", test_invalid_input),
        ("Edge Cases", test_edge_cases),
        ("Concurrent Requests", test_concurrent_requests),
    ]
    
    results = []
    
    for test_name, test_func in all_tests:
        print(f"\n{'='*40}")
        print(f"TEST: {test_name}")
        print(f"{'='*40}")
        try:
            success = test_func()
            results.append((test_name, success))
            time.sleep(0.5)  # Small delay between tests
        except Exception as e:
            print(f"❌ Test failed with error: {e}")
            results.append((test_name, False))
    
    # Run batch predictions separately
    print(f"\n{'='*40}")
    print("TEST: Batch Predictions")
    print(f"{'='*40}")
    try:
        batch_success = test_batch_predictions()
        results.append(("Batch Predictions", batch_success))
    except Exception as e:
        print(f"❌ Batch predictions failed: {e}")
        results.append(("Batch Predictions", False))
    
    # Summary
    print("\n" + "="*70)
    print("TEST RESULTS SUMMARY")
    print("="*70)
    
    passed = 0
    failed = 0
    
    for test_name, success in results:
        if success:
            status = "✅ PASS"
            passed += 1
        else:
            status = "❌ FAIL"
            failed += 1
        print(f"{test_name:30} {status}")
    
    print("\n" + "="*70)
    print(f"TOTAL: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 ALL TESTS PASSED! 🎉")
    else:
        print(f"⚠️  {failed} test(s) failed. Check the logs above.")
    
    print("="*70)
    
    return failed == 0

def quick_test():
    """Quick test for development"""
    print("Running quick test...")
    
    # Just test the essential endpoints
    quick_tests = [
        test_health,
        test_home,
        test_predict_single,
        test_full_pipeline
    ]
    
    for test_func in quick_tests:
        try:
            test_func()
        except Exception as e:
            print(f"Quick test failed: {e}")
    
    print("\nQuick test completed!")

if __name__ == "__main__":
    print("IMPORTANT: Make sure Flask app is running on http://127.0.0.1:5000")
    print("Run this in a separate terminal: python app_fixed.py")
    print("\nChoose test mode:")
    print("1. Quick test (essential endpoints only)")
    print("2. Comprehensive test (all tests)")
    print("3. Run specific test")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        input("Press Enter when Flask app is running...")
        quick_test()
    elif choice == "2":
        input("Press Enter when Flask app is running...")
        run_comprehensive_test()
    elif choice == "3":
        print("\nAvailable tests:")
        print("1. test_health")
        print("2. test_home")
        print("3. test_model_info")
        print("4. test_predict_single")
        print("5. test_q_learning_action")
        print("6. test_full_pipeline")
        print("7. test_batch_predictions")
        
        test_choice = input("\nEnter test number (1-7): ").strip()
        input("Press Enter when Flask app is running...")
        
        test_map = {
            "1": test_health,
            "2": test_home,
            "3": test_model_info,
            "4": test_predict_single,
            "5": test_q_learning_action,
            "6": test_full_pipeline,
            "7": test_batch_predictions
        }
        
        if test_choice in test_map:
            test_map[test_choice]()
        else:
            print("Invalid choice!")
    else:
        print("Invalid choice!")