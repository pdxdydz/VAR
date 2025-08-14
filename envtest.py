import torch
import PIL
import huggingface_hub
import numpy
import pytz
import transformers
import tap

def check_env():
    print(f"PyTorch 版本: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA 可用: {cuda_available}")
    if cuda_available:
        device_count = torch.cuda.device_count()
        print(f"可用 GPU 数量: {device_count}")
        for i in range(device_count):
            print(f"GPU {i} 名称: {torch.cuda.get_device_name(i)}")
    else:
        print("未检测到可用的 CUDA 设备。")

if __name__ == "__main__":
    check_env()
    print("所有依赖包均已成功导入！")
