#!/usr/bin/env python3
"""
Test script for ALPR Flask API

This script tests the Flask API endpoints with sample requests.

Usage:
    python test_api.py
"""

import requests
import json
from pathlib import Path

# Configuration
API_BASE_URL = "http://localhost:5000"
TEST_IMAGE_PATH = "test_image.jpg"  # Replace with your test image path
TEST_VIDEO_PATH = "test_video.mp4"  # Replace with your test video path


def print_response(response, title):
    """Print formatted response."""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)
    print(f"Status Code: {response.status_code}")
    print(f"Content-Type: {response.headers.get('Content-Type')}")
    
    if 'application/json' in response.headers.get('Content-Type', ''):
        print("\nJSON Response:")
        print(json.dumps(response.json(), indent=2))
    elif 'text/csv' in response.headers.get('Content-Type', ''):
        print("\nCSV Response:")
        print(response.text[:500])  # Print first 500 chars
    else:
        print("\nResponse:")
        print(response.text[:500])


def test_health_check():
    """Test health check endpoint."""
    url = f"{API_BASE_URL}/health"
    response = requests.get(url)
    print_response(response, "Health Check")
    return response.status_code == 200


def test_single_image_json():
    """Test single image detection with JSON response."""
    if not Path(TEST_IMAGE_PATH).exists():
        print(f"\n⚠️  Skipping: {TEST_IMAGE_PATH} not found")
        return False
    
    url = f"{API_BASE_URL}/api/v1/detect"
    
    with open(TEST_IMAGE_PATH, 'rb') as f:
        files = {'file': f}
        data = {
            'format': 'json',
            'save_local': 'true',
            'save_image': 'true'
        }
        response = requests.post(url, files=files, data=data)
    
    print_response(response, "Single Image Detection (JSON)")
    return response.status_code == 200


def test_single_image_csv():
    """Test single image detection with CSV response."""
    if not Path(TEST_IMAGE_PATH).exists():
        print(f"\n⚠️  Skipping: {TEST_IMAGE_PATH} not found")
        return False
    
    url = f"{API_BASE_URL}/api/v1/detect"
    
    with open(TEST_IMAGE_PATH, 'rb') as f:
        files = {'file': f}
        data = {
            'format': 'csv',
            'save_local': 'true'
        }
        response = requests.post(url, files=files, data=data)
    
    print_response(response, "Single Image Detection (CSV)")
    return response.status_code == 200


def test_batch_detection():
    """Test batch image detection."""
    # Create test image paths (modify as needed)
    test_images = [TEST_IMAGE_PATH]
    
    # Check if files exist
    existing_images = [img for img in test_images if Path(img).exists()]
    
    if not existing_images:
        print(f"\n⚠️  Skipping: No test images found")
        return False
    
    url = f"{API_BASE_URL}/api/v1/detect/batch"
    
    files = [('files[]', open(img, 'rb')) for img in existing_images]
    data = {'format': 'json'}
    
    response = requests.post(url, files=files, data=data)
    
    # Close file handles
    for _, f in files:
        f.close()
    
    print_response(response, "Batch Detection")
    return response.status_code == 200


def test_video_detection():
    """Test video detection."""
    if not Path(TEST_VIDEO_PATH).exists():
        print(f"\n⚠️  Skipping: {TEST_VIDEO_PATH} not found")
        return False
    
    url = f"{API_BASE_URL}/api/v1/detect/video"
    
    with open(TEST_VIDEO_PATH, 'rb') as f:
        files = {'file': f}
        data = {
            'format': 'json',
            'skip_frames': '5'  # Process every 5th frame
        }
        response = requests.post(url, files=files, data=data)
    
    print_response(response, "Video Detection")
    return response.status_code == 200


def test_invalid_request():
    """Test error handling with invalid request."""
    url = f"{API_BASE_URL}/api/v1/detect"
    
    # Send request without file
    response = requests.post(url)
    
    print_response(response, "Invalid Request (No File)")
    return response.status_code == 400


def main():
    """Run all tests."""
    print("\n" + "🚀 Starting ALPR API Tests".center(60))
    print("="*60)
    
    tests = [
        ("Health Check", test_health_check),
        ("Single Image (JSON)", test_single_image_json),
        ("Single Image (CSV)", test_single_image_csv),
        ("Batch Detection", test_batch_detection),
        ("Video Detection", test_video_detection),
        ("Invalid Request", test_invalid_request),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except requests.exceptions.ConnectionError:
            print(f"\n❌ Failed to connect to API at {API_BASE_URL}")
            print("Make sure the Flask server is running: python app.py")
            return
        except Exception as e:
            print(f"\n❌ Error in {test_name}: {e}")
            results[test_name] = False
    
    # Print summary
    print("\n" + "="*60)
    print(" Test Summary".center(60))
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:.<40} {status}")
    
    total = len(results)
    passed = sum(results.values())
    print("\n" + f"Total: {passed}/{total} tests passed".center(60))
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
