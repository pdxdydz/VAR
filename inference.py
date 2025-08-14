import os
import os.path as osp
import torch, torchvision
import random
import numpy as np
import PIL.Image as PImage, PIL.ImageDraw as PImageDraw
 
# 通过禁用默认的参数初始化方法来提高速度
setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)      # 禁用 Linear 层的参数初始化
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)   # 禁用 LayerNorm 层的参数初始化
# 导入模型构建函数
from models import VQVAE, build_vae_var
import dist
 
MODEL_DEPTH = 16    # TODO: =====>请指定模型的深度<=====
assert MODEL_DEPTH in {16, 20, 24, 30}    # 确保模型深度是合法的（16, 20, 24, 30）
 
# 指定本地文件路径（假设权重文件下载到当前目录）
vae_ckpt = './checkpoint/vae_ch160v4096z32.pth'
var_ckpt = f'./local_output/ar-ckpt-ep119.pth'
 
# 如果 VAE 或 VAR 的检查点文件不存在，则从 Hugging Face 下载
# 若文件已存在，本行代码会被跳过
if not osp.exists(vae_ckpt):
    print(f"VAE checkpoint not found locally. Please download it: {vae_ckpt}")
if not osp.exists(var_ckpt):
    print(f"VAR checkpoint not found locally. Please download it: {var_ckpt}")
 
# 构建 VAE 和 VAR 模型
patch_nums = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)

# 优先选择空闲显存最多的 GPU，避免默认占用已满的 GPU0/1
if torch.cuda.is_available():
    try:
        num_devices = torch.cuda.device_count()
        free_bytes_per_dev = [torch.cuda.mem_get_info(i)[0] for i in range(num_devices)]
        best_dev_idx = int(np.argmax(free_bytes_per_dev))
        torch.cuda.set_device(best_dev_idx)
        dist.set_gpu_id(best_dev_idx)
        device = f'cuda:{best_dev_idx}'
        print(f"[device] use {device}, free={(free_bytes_per_dev[best_dev_idx] / (1024**3)):.2f} GiB")
    except Exception as _e:
        device = 'cuda'
else:
    device = 'cpu'
if 'vae' not in globals() or 'var' not in globals():    # 如果 VAE 或 VAR 模型尚未定义
    vae, var = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,    # hard-coded VQVAE hyperparameters
        device=device, patch_nums=patch_nums,
        num_classes=1000, depth=MODEL_DEPTH, shared_aln=False,
    )
# 加载模型的检查点文件
vae.load_state_dict(torch.load(vae_ckpt, map_location='cpu'), strict=True)
var.load_state_dict(torch.load(var_ckpt, map_location='cpu')['trainer']['var_wo_ddp'], strict=True)
 # 将模型设置为评估模式（禁用 dropout 和 batch normalization 等训练特性）
vae.eval(), var.eval()
for p in vae.parameters(): p.requires_grad_(False)   # 禁用 VAE 模型参数的梯度计算
for p in var.parameters(): p.requires_grad_(False)   # 禁用 VAR 模型参数的梯度计算
print(f'prepare finished.')    # 输出准备完成的消息
 
# 设置一些参数
seed = 0  # 随机种子，确保实验的可重复性
torch.manual_seed(seed)  # 设置 PyTorch 的随机种子
num_sampling_steps = 250  # 采样步数，用于生成图像时的迭代次数
cfg = 0.1  # Classifier-Free Guidance (CFG) 强度，决定条件引导的权重
#class_labels = (980, 980, 437, 437)  # 类别标签，指定每个样本的标签（用于条件生成）
class_labels = (437,437,437,437, 437, 437)
more_smooth = False  # 设置是否使用平滑输出（True 表示使用，False 表示不使用）
 
# 设置随机种子，确保实验的可重复性
torch.manual_seed(seed)  # 设置 PyTorch 随机种子
random.seed(seed)  # 设置 Python 的随机模块种子
np.random.seed(seed)  # 设置 NumPy 的随机种子
torch.backends.cudnn.deterministic = True  # 使用确定性算法（确保每次运行的结果相同）
torch.backends.cudnn.benchmark = False  # 禁用 cudnn 优化，因为我们不需要提高计算性能
 
# 配置使用 TF32 计算（仅适用于支持 TF32 的硬件，如 A100）
tf32 = True  # 设置是否启用 TF32
torch.backends.cudnn.allow_tf32 = bool(tf32)  # 设置 cudnn 允许使用 TF32
torch.backends.cuda.matmul.allow_tf32 = bool(tf32)  # 设置 CUDA 计算允许使用 TF32
torch.set_float32_matmul_precision('high' if tf32 else 'highest')  # 设置浮点数矩阵乘法精度
 
# 采样过程
B = len(class_labels)  # B 是样本的数量（即类标签的数量）
label_B: torch.LongTensor = torch.tensor(class_labels, device=device)  # 将类标签转换为张量，并放置到指定设备上
 

# 生成f_hat还是图片
f_hat_only = False
# 使用推理模式进行采样
with torch.inference_mode():  # 禁用梯度计算，提升推理速度
    with torch.autocast('cuda', enabled=True, dtype=torch.float16, cache_enabled=True):  # 使用混合精度（bfloat16 或 float16）
        # 使用自回归推理与 Classifier-Free Guidance (CFG)
        recon_B3HW = var.autoregressive_infer_cfg(
            B=B,  # 样本数量
            label_B=label_B,  # 类别标签
            cfg=cfg,  # CFG 强度
            top_k=900,  # 限制采样的候选个数，决定生成过程的多样性
            top_p=0.95,  # 限制采样的累积概率，进一步控制生成多样性
            g_seed=seed,  # 随机种子，确保结果的可重复性
            more_smooth=more_smooth,  # 是否要求更平滑的输出（可控制生成图像的平滑度）
            f_hat_only=f_hat_only
        )
 
# 保存图像
output_dir = 'generated_images'  # 保存图像的文件夹
if not os.path.exists(output_dir):  
    os.makedirs(output_dir)
 
if(f_hat_only):
    # 当f_hat_only=True时，recon_B3HW实际上是fhat张量列表，需要保存为txt文件
    print("f_hat_only=True: 保存每个阶段的fhat张量为txt文件")
    
    # recon_B3HW现在是一个列表，包含每个阶段的fhat张量
    for stage_idx, stage_fhats in enumerate(recon_B3HW):
        print(f"\n处理第{stage_idx+1}个样本的fhat:")
        
        # 每个样本的fhat列表包含所有阶段的fhat
        for fhat_idx, fhat_tensor in enumerate(stage_fhats):
            # 将fhat张量转换为numpy数组并保存为txt文件
            fhat_np = fhat_tensor.detach().cpu().numpy()
            txt_filename = os.path.join(output_dir, f'sample_{stage_idx+1}_stage_{fhat_idx+1}_fhat.txt')
            
            # 保存为txt文件，使用numpy的savetxt
            np.savetxt(txt_filename, fhat_np.reshape(fhat_np.shape[0], -1), 
                       fmt='%.6f', delimiter=' ', 
                       header=f'fhat tensor shape: {fhat_np.shape}')
            print(f"  阶段{fhat_idx+1} fhat saved at: {txt_filename}")
            print(f"  阶段{fhat_idx+1} fhat shape: {fhat_np.shape}")
        
        # 显示每个样本的基本信息
        print(f"  样本{stage_idx+1}总阶段数: {len(stage_fhats)}")
        print(f"  每个阶段fhat形状: {stage_fhats[0].shape}")
        print(f"  fhat数据类型: {stage_fhats[0].dtype}")
        print(f"  fhat数值范围: [{stage_fhats[0].min().item():.6f}, {stage_fhats[0].max().item():.6f}]")
    
    # 显示总体信息
    print(f"\n总样本数: {len(recon_B3HW)}")
    print(f"每个样本的阶段数: {len(recon_B3HW[0])}") 
else:
    # 当f_hat_only=False时，recon_B3HW是图像张量，保存为图像文件
    print("f_hat_only=False: 保存图像张量为png文件")
    for idx, img_tensor in enumerate(recon_B3HW):
        img = img_tensor.permute(1, 2, 0).mul(255).byte().cpu().numpy()  
        pil_img = PImage.fromarray(img) 
        image_filename = os.path.join(output_dir, f'generated_image_{idx+1}.png')
        pil_img.save(image_filename)
        print(f"Image {idx+1} saved at: {image_filename}")
    
    # 显示图像
    chw = torchvision.utils.make_grid(recon_B3HW, nrow=1, padding=0, pad_value=1.0) 
    chw = chw.permute(1, 2, 0).mul_(255).cpu().numpy()  
    chw = PImage.fromarray(chw.astype(np.uint8)) 
    chw.show()
