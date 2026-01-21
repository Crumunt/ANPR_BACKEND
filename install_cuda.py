#!/usr/bin/env python3
"""
GPU/CUDA Installation Helper for ALPR System

This script helps install the correct PyTorch version with CUDA support
for NVIDIA GPUs (tested on RTX 3050).

Usage:
    python install_cuda.py          # Auto-detect and install
    python install_cuda.py --cuda121  # Force CUDA 12.1
    python install_cuda.py --cuda118  # Force CUDA 11.8
    python install_cuda.py --cpu      # CPU only (no GPU)

Requirements:
    - NVIDIA GPU with CUDA support (Compute Capability 5.0+)
    - NVIDIA Driver 525+ for CUDA 12.x or 450+ for CUDA 11.x
    - Python 3.8+
"""

import subprocess
import sys
import argparse


def get_nvidia_driver_version():
    """Get NVIDIA driver version if available."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return result.stdout.strip().split('\n')[0]
    except FileNotFoundError:
        pass
    return None


def get_cuda_version():
    """Get CUDA version from nvidia-smi."""
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            # Parse CUDA version from nvidia-smi output
            for line in result.stdout.split('\n'):
                if 'CUDA Version' in line:
                    parts = line.split('CUDA Version:')
                    if len(parts) > 1:
                        version = parts[1].strip().split()[0]
                        return version
    except FileNotFoundError:
        pass
    return None


def get_gpu_name():
    """Get GPU name."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return result.stdout.strip().split('\n')[0]
    except FileNotFoundError:
        pass
    return None


def install_pytorch(cuda_version: str):
    """Install PyTorch with specified CUDA version."""
    if cuda_version == 'cpu':
        index_url = 'https://download.pytorch.org/whl/cpu'
        print("\n📦 Installing PyTorch (CPU only)...")
    elif cuda_version == '12.1':
        index_url = 'https://download.pytorch.org/whl/cu121'
        print("\n📦 Installing PyTorch with CUDA 12.1...")
    elif cuda_version == '11.8':
        index_url = 'https://download.pytorch.org/whl/cu118'
        print("\n📦 Installing PyTorch with CUDA 11.8...")
    else:
        print(f"❌ Unsupported CUDA version: {cuda_version}")
        return False
    
    cmd = [
        sys.executable, '-m', 'pip', 'install',
        'torch>=2.0.0', 'torchvision>=0.15.0',
        '--index-url', index_url,
        '--upgrade'
    ]
    
    print(f"Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    
    return result.returncode == 0


def verify_installation():
    """Verify PyTorch installation and CUDA availability."""
    print("\n🔍 Verifying installation...")
    
    try:
        import torch
        print(f"  ✅ PyTorch version: {torch.__version__}")
        print(f"  ✅ CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"  ✅ CUDA version: {torch.version.cuda}")
            print(f"  ✅ cuDNN version: {torch.backends.cudnn.version()}")
            print(f"  ✅ GPU count: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"  ✅ GPU {i}: {props.name}")
                print(f"      Memory: {props.total_memory / 1024**3:.1f} GB")
                print(f"      Compute Capability: {props.major}.{props.minor}")
            
            # Quick test
            print("\n🧪 Running quick GPU test...")
            x = torch.rand(1000, 1000).cuda()
            y = torch.rand(1000, 1000).cuda()
            z = torch.mm(x, y)
            print("  ✅ GPU computation test passed!")
            
            return True
        else:
            print("  ⚠️  CUDA not available - running on CPU")
            return True
            
    except ImportError as e:
        print(f"  ❌ PyTorch not installed: {e}")
        return False
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Install PyTorch with CUDA support')
    parser.add_argument('--cuda121', action='store_true', help='Install with CUDA 12.1')
    parser.add_argument('--cuda118', action='store_true', help='Install with CUDA 11.8')
    parser.add_argument('--cpu', action='store_true', help='Install CPU-only version')
    parser.add_argument('--verify-only', action='store_true', help='Only verify existing installation')
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 ALPR System - GPU/CUDA Installation Helper")
    print("=" * 60)
    
    # Get system info
    driver_version = get_nvidia_driver_version()
    cuda_version = get_cuda_version()
    gpu_name = get_gpu_name()
    
    print("\n📊 System Information:")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  GPU: {gpu_name or 'Not detected'}")
    print(f"  NVIDIA Driver: {driver_version or 'Not installed'}")
    print(f"  CUDA Version: {cuda_version or 'Not detected'}")
    
    if args.verify_only:
        verify_installation()
        return
    
    # Determine CUDA version to install
    if args.cpu:
        target_cuda = 'cpu'
    elif args.cuda121:
        target_cuda = '12.1'
    elif args.cuda118:
        target_cuda = '11.8'
    elif cuda_version:
        # Auto-detect based on installed CUDA
        major_version = float(cuda_version.split('.')[0])
        if major_version >= 12:
            target_cuda = '12.1'
            print(f"\n🎯 Auto-detected CUDA {cuda_version} → Using CUDA 12.1 wheels")
        elif major_version >= 11:
            target_cuda = '11.8'
            print(f"\n🎯 Auto-detected CUDA {cuda_version} → Using CUDA 11.8 wheels")
        else:
            print(f"\n⚠️  CUDA {cuda_version} is too old. Installing CPU version.")
            target_cuda = 'cpu'
    else:
        print("\n⚠️  No NVIDIA GPU detected. Installing CPU version.")
        target_cuda = 'cpu'
    
    # RTX 3050 specific recommendations
    if gpu_name and '3050' in gpu_name:
        print(f"\n💡 RTX 3050 Detected!")
        print("   Recommended: CUDA 12.1 for best performance")
        print("   The RTX 3050 has 4GB VRAM - consider using:")
        print("   - Smaller batch sizes (batch=8 or 16)")
        print("   - FP16 inference for memory efficiency")
    
    # Install PyTorch
    success = install_pytorch(target_cuda)
    
    if success:
        print("\n✅ PyTorch installation completed!")
        verify_installation()
        
        print("\n" + "=" * 60)
        print("📝 Next Steps:")
        print("=" * 60)
        print("1. Install remaining dependencies:")
        print("   pip install -r requirements.txt")
        print("")
        print("2. Run the ALPR system:")
        print("   python run_prediction.py --model best.pt --source video.mp4")
        print("")
        print("3. For optimal RTX 3050 performance, use:")
        print("   python run_prediction.py --model best.pt --source video.mp4 --device 0")
        print("=" * 60)
    else:
        print("\n❌ Installation failed. Please check the error messages above.")
        sys.exit(1)


if __name__ == '__main__':
    main()
