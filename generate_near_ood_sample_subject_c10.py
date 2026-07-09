import os
from argparse import ArgumentParser

import torch
import torchvision.transforms as trn
from resnet import ResNet_Model
import numpy as np
import random
from PIL import Image
from tqdm import tqdm

from diffusion_inpainting_pipeline import StableDiffusionInpaintPipeline
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint import retrieve_timesteps
from diffusers.utils.torch_utils import randn_tensor

from datasets_subject import CleanedCifar10
import torch.nn.functional as F


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--device", type=str, choices=('cpu', 'cuda'))
    parser.add_argument("--lr", type=float, default=2e11)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--iter", type=int, default=8)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--strength", type=float, default=0.7)
    parser.add_argument("--guidance_scale", type=float, default=8)
    parser.add_argument("--sigmas", type=int, default=None)
    parser.add_argument("--crops_coords", type=int, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--resize_mode", type=str, default='default')
    parser.add_argument("--data-dir", type=str, default='path/to/imagenet')
    parser.add_argument("--cleaned-dir", type=str, default='cleaned_c10/')
    parser.add_argument("--save-dir", type=str, default='path/to/save')
    parser.add_argument("--context-dir", type=str, default='texts/matched_info_c10.jsonl')
    parser.add_argument("--similar_words-dir", type=str, default='similar_words_c10/simiar_words_c10.pkl')
    parser.add_argument("--method", type=str, default='softmax')
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--resnet_weights", type=str, default='models/cifar10_res34_weights.pt')
    parser.add_argument('--m_out', type=float, default=-3.,
                        help='margin for out-distribution; below this value will be penalized')

    args = parser.parse_args()
    return args

# pipe, [(512, 512), (512, 512)], generator, 0.6, None, 2, 20, None, 512, 512, 'cuda', None, 'default'
@torch.no_grad()
def prepare_latents(pipe, init_image, generator, strength, sigmas, bs, num_inference_steps, timesteps,
                    height, width, device, crops_coords, resize_mode):

    # 将 PIL 图像转为 tensor 放到 GPU, 同时可以指定大小、裁剪区域和缩放模式
    # torch.Size([2, 3, 512, 512])
    images = pipe.image_processor.preprocess(init_image, height=height,
                                             width=width, crops_coords=crops_coords,
                                             resize_mode=resize_mode).to(device)

    # 准备潜在空间(latent)的张量
    # pipe.prepare_latents(
    #     bs,                  # batch size, 2
    #     4,                   # latent 的通道数, 固定为 4
    #     height,              # 输入图像高度, 512, 图像 latent 形状一般是 [batch_size, 4, H/8, W/8]
    #     width,               # 输入图像宽度, 512, 图像 latent 形状一般是 [batch_size, 4, H/8, W/8]
    #     images.dtype,        # 数据类型, torch.float32
    #     images.device,       # 放置设备, device(type='cuda', index=0)
    #     generator,           # torch.Generator, 用于固定随机种子
    #     image=images,        # 输入图像张量, torch.Size([2, 3, 512, 512])
    #     return_noise=True,   # 是否返回随机初始化的噪声 latent, True
    #     return_image_latents=True  # 是否返回对应的图像 latent, True
    # )
    # torch.Size([2, 4, 64, 64]), torch.Size([2, 4, 64, 64]), torch.Size([2, 4, 64, 64])
    _, noise, image_latents = pipe.prepare_latents(bs, 4, height, width, images.dtype, images.device, generator,
                                                   image=images,
                                                   return_noise=True,
                                                   return_image_latents=True)
    # 输入: scheduler, 20, cuda, None, None
    # 根据 scheduler 和 num_inference_steps (预期的推理步数), 生成逆扩散需要用到的时间步序列 timesteps
    # 由于 T=1000 (训练阶段定义) 、num_inference_steps=20 (预期的推理步数), 因此间隔为 50。所以 20 控制了每一步去噪的精细程度
    # timesteps: tensor([951, 901, 901, 851, 801, 751, 701, 651, 601, 551, 501, ... , 151, 101, 51, 1])
    # DDIM 可以跳步所以不需要和 DDPM 一样 1000 -> 999 -> 998 -> 1, 而是 1000 -> 951 -> 901 -> 1。
    # num_inference_steps: 20
    timesteps, num_inference_steps = retrieve_timesteps(
        pipe.scheduler, num_inference_steps, device, timesteps, sigmas
    )
    # 输入: 20, 0.6, device(type='cuda', index=0)
    # 根据 strength 计算实际使用的时间步范围:
    # 逆扩散起点: 999 * 0.6 ≈ 600
    # 实际推理步数: 20 * 0.6 = 12
    # 因此, 从 timestep≈600 开始, 执行 12 步去噪。所以 strength=0.6 控制了生成图像的保留原图比例和重绘程度
    # timesteps: tensor([601, 551, 501, 451, 401, 351, 301, 251, 201, 151, 101, 51, 1])
    # num_inference_steps: 12
    timesteps, num_inference_steps = pipe.get_timesteps(
        num_inference_steps,
        strength,
        device,
        # denoising_start=None,
    )
    # torch.Size([2, 3, 512, 512]), torch.Size([2, 4, 64, 64]), torch.Size([2, 4, 64, 64]), torch.Size([13])
    return images, image_latents, noise, timesteps


def get_loss(model, images, methods, device, m_out):  # resnet34, torch.Size([2, 3, 32, 32]), 'energy', 'cuda', -3.0
    # 计算 logits
    logits = model(images)  # torch.Size([2, 10])

    if methods == 'msp':  # False
        logits = torch.nn.functional.softmax(model(images), dim=1)
        loss = torch.nn.functional.kl_div(logits, torch.ones(1000).to(device) / 1000.0)
    elif methods == 'energy':  # True
        # 希望 energy 大于 m_out, 即希望 -energy 更小, 更 OOD
        logits = - torch.logsumexp(logits, dim=1)  # torch.Size([2])
        loss = torch.pow(F.relu(m_out - logits), 2).mean()  # tensor(2.2069)
        print(f'logits: {logits.tolist()}, Loss: {loss.item()}')

    return loss  # tensor(2.2069)


def worker_init_fn(worker_id):
    seed = 42 + worker_id  # 每个 worker 不同种子
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def train():
    args = parse_args()

    # /home/zrf/datasets/CIFAR10, cleaned_c10/, texts/matched_info_c10.jsonl,
    # similar_words_c10/simiar_words_c10.pkl, 512, 512
    # len(dataset) = 500
    dataset = CleanedCifar10(args.data_dir, args.cleaned_dir, args.context_dir, args.similar_words_dir,
                             args.height, args.width, transform=None)
    # len(dataloader) = 250
    dataloader = torch.utils.data.DataLoader(dataset, args.batch_size, shuffle=False, num_workers=0,
                                             pin_memory=True, collate_fn=dataset.collate_fn,
                                             worker_init_fn=worker_init_fn)
    print(f'Length of dataset: {len(dataset)}')
    # 从 Hugging Face 加载模型 pipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained("sd2-community/stable-diffusion-2-inpainting").to(args.device)
    # torch.Generator 是 PyTorch 用来产生随机数的对象
    # 创建一个随机数生成器, 并把随机种子固定为 0, 每次运行都会生成完全相同的随机噪声,用来确保 Diffusion 的随机噪声可复现。
    generator = torch.Generator(device=args.device).manual_seed(0)

    # 创建 ResNet-34 模型, 并加载预训练权重, 权重是用 CE Loss 训练
    backbone = ResNet_Model(name='resnet34', num_classes=args.num_classes).to(args.device)
    backbone.load_state_dict(torch.load(args.resnet_weights))
    # 获取 ResNet-34 预训练权重对应的图像预处理流程
    mean = [x / 255 for x in [125.3, 123.0, 113.9]]
    std = [x / 255 for x in [63.0, 62.1, 66.7]]
    transform = trn.Compose([trn.Resize(32), trn.CenterCrop(32), trn.Normalize(mean, std)])
    # 切换为评估模式, 禁用训练阶段的特殊机制：如 Dropout 和 BatchNorm。
    backbone.eval()

    # [(512, 512), (512, 512)],
    # [(512, 512), (512, 512)],
    # ['A photo of a jumpseat with background.', 'A photo of a citationjet with runway, terminal building.'],
    # ['airplane', 'airplane'],
    # ['airplane_500.jpeg', 'airplane_3647.jpeg']
    for idx, (init_images, mask_images, prompts, cates, files) in tqdm(enumerate(dataloader), total=len(dataloader)):
        bs = len(init_images)  # 2

        with torch.no_grad():
            # torch.Size([2, 3, 512, 512]), torch.Size([2, 4, 64, 64]), torch.Size([2, 4, 64, 64]), torch.Size([13])
            images, image_latents, noises, timesteps = prepare_latents(
                pipe, init_images, generator, args.strength,
                args.sigmas, bs, args.num_inference_steps, args.timesteps,
                args.height, args.width, pipe.unet.device, args.crops_coords, args.resize_mode)

        for i in range(args.iter):  # range(0, 3), 每一次生成都要迭代三次优化噪声
            # torch.Size([2, 4, 64, 64]), torch.Size([2, 4, 64, 64]), tensor([601], device='cuda:0')
            # 把 noises 添加到 image_latents 上实现一步加噪, 噪声级别 (timestep scale) 为 t=601
            noise_latents = pipe.scheduler.add_noise(image_latents, noises, timesteps[:1])  # torch.Size([2, 4, 64, 64])

            with torch.no_grad():
                # 将 mask 图像转为 tensor 放到 GPU, 同时可以指定大小、裁剪区域和缩放模式
                # 白色（1）→ 重绘区域
                # 黑色（0）→ 保留区域
                mask = pipe.mask_processor.preprocess(
                    mask_images, height=args.height, width=args.width,
                    resize_mode=args.resize_mode, crops_coords=args.crops_coords
                ).to(args.device)  # torch.Size([2, 1, 512, 512]), 全是 1

                # torch.Size([2, 3, 512, 512]), torch.Size([2, 1, 512, 512])
                # 保留了原图不重绘区域的内容
                masked_image_latents = images * (mask < 0.5)  # torch.Size([2, 3, 512, 512]), 全是 0

                # 调用 Stable Diffusion Inpainting Pipeline，并返回最终的 latent 图像
                # 原图：      mask_image：      masked_image_latents：
                # [A B C]     [0 1 0]               [A 0 C]
                latents = pipe(
                    prompt=prompts,  # 文本提示, 用于指导重绘 ['A photo of a citationjet with background.', 'A photo of a autogyro with runway, terminal building.']
                    # image=init_image,
                    mask_image=mask_images,  # 重绘的区域, 全为 1 即整张图像都需要重绘, [(512, 512), (512, 512)]
                    latents=noise_latents,  # 一步加噪的噪声图, torch.Size([2, 4, 64, 64])
                    masked_image_latents=masked_image_latents,  # 保留了原图不重绘区域的内容, torch.Size([2, 3, 512, 512])
                    guidance_scale=args.guidance_scale,  # 控制文本提示强度, 越大越强依赖 prompt, 8
                    num_inference_steps=args.num_inference_steps,  # 预期的推理步数, 20, 给定 T=1000 和 20 得到 [951, 901, ... , 1]
                    strength=args.strength,  # 控制重绘程度, 0.6, 从 999*0.6≈600 开始, 执行 20*0.6=12 步去噪, [601, 551, ... , 1]
                    generator=generator,  # 随机数生成器, 控制随机性和可复现性
                    output_type="latent"  # 输出 latent 而不是图像
                ).images  # torch.Size([2, 4, 64, 64]), 代表重绘后的图像的 VAE latent

                # False
                has_latents_mean = hasattr(pipe.vae.config, "latents_mean") and pipe.vae.config.latents_mean is not None
                # False
                has_latents_std = hasattr(pipe.vae.config, "latents_std") and pipe.vae.config.latents_std is not None

                if has_latents_mean and has_latents_std:  # False
                    latents_mean = (torch.tensor(pipe.vae.config.latents_mean
                                                 ).view(1, 4, 1, 1).to(latents.device, latents.dtype))
                    latents_std = (torch.tensor(pipe.vae.config.latents_std
                                                ).view(1, 4, 1, 1).to(latents.device, latents.dtype))
                    latents = latents * latents_std / pipe.vae.config.scaling_factor + latents_mean
                else:
                    # 将 latent 缩放到 VAE 期望的幅值范围
                    # torch.Size([2, 4, 64, 64]), 0.18215
                    latents = latents / pipe.vae.config.scaling_factor  # torch.Size([2, 4, 64, 64])

                if args.iter == 1:  # False
                    image_gen = pipe.vae.decode(latents, return_dict=False)[0]
                    image_gen = (image_gen / 2 + 0.5).clamp(0, 1)
                    break

            with torch.enable_grad():  # 开启梯度计算
                latents.requires_grad_(True)  # 让 latents 能够被优化, torch.Size([2, 4, 64, 64])
                # 用 VAE 把 latent 解码成图像
                # return_dict=False 的作用是：
                # True 时返回一个字典: { "sample": image_tensor }
                # False 时返回一个 tuple: (image_tensor,)
                image_gen = pipe.vae.decode(latents, return_dict=False)[0]  # torch.Size([2, 3, 512, 512])
                # 将 image_gen 从 [-1, 1] 范围线性映射到 [0, 1]
                image_gen = (image_gen / 2 + 0.5).clamp(0, 1)  # torch.Size([2, 3, 512, 512])
                # 对生成图像 image_gen 进行 ResNet34 对应的预处理 (mean、std、resize、crop), 并放到 GPU 上
                image_in = transform(image_gen).to(args.device)  # torch.Size([2, 3, 32, 32])
                # resnet34, torch.Size([2, 3, 32, 32]), energy, cuda, -3.0
                loss = get_loss(backbone, image_in, args.method, args.device, args.m_out)  # tensor(7.7414)
                loss.backward()
                # noises = torch.Size([2, 4, 64, 64]) - torch.Size([2, 4, 64, 64]) * 10.0
                noises = noises - latents.grad * args.lr  # 每一次生成都要迭代三次用大学习率优化噪声
            # if latents.grad is not None:
            #     latents.grad.zero_()

        with torch.no_grad():
            # 把 image_gen 从 [0, 1] 转成 [0, 255]，并且切断梯度追踪
            image_gen = (image_gen * 255).round().detach()  # torch.Size([2, 3, 512, 512])
            image_gen = image_gen.cpu().to(torch.uint8).permute(0, 2, 3, 1).numpy()  # (2, 512, 512, 3)

            for i in range(bs):  # range(0, 2)
                # (ood_generated_samples/near_energy, airplane)
                save_dir = os.path.join(args.save_dir, cates[i])  # ood_generated_samples/near_energy/airplane
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                img = Image.fromarray(image_gen[i])  # (512, 512, 3)
                name, format = files[i].split('.')  # ['airplane_500', 'jpeg']
                # ood_generated_samples/near_energy, airplane, airplane_500_ood.jpeg
                # ood_generated_samples/near_energy/airplane/airplane_500_ood.jpeg
                img.save(os.path.join(args.save_dir, cates[i], f'{name}_ood.{format}'))


if __name__ == "__main__":
    train()