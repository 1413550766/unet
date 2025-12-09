import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from unet import UNet
from utils.data_vis import plot_img_and_mask


def preprocess(pil_img, scale=1.0, is_mask=False):
    """
    统一图像预处理函数
    """
    w, h = pil_img.size
    newW, newH = int(w * scale), int(h * scale)

    pil_img = pil_img.resize((newW, newH), resample=Image.NEAREST if is_mask else Image.BICUBIC)
    img_np = np.array(pil_img)

    if not is_mask and img_np.ndim == 2:
        img_np = np.expand_dims(img_np, axis=2)

    # HWC -> CHW
    if img_np.ndim == 3:
        img_np = img_np.transpose((2, 0, 1))

    if not is_mask:
        img_np = img_np / 255.0  # normalize to [0,1]

    if is_mask:
        img_np = img_np.astype(np.int64)

    return img_np


def predict_img(net, full_img, device, scale_factor=1.0, out_threshold=0.5):
    """
    预测单张图片 mask
    """
    net.eval()
    img_tensor = torch.from_numpy(preprocess(full_img, scale=scale_factor, is_mask=False)).unsqueeze(0)
    img_tensor = img_tensor.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img_tensor)

        if net.n_classes > 1:
            probs = F.softmax(output, dim=1)
        else:
            probs = torch.sigmoid(output)

        probs = probs.squeeze(0)

        tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(full_img.size[1]),
            transforms.ToTensor()
        ])
        probs = tf(probs.cpu())
        full_mask = probs.squeeze().cpu().numpy()

    return full_mask > out_threshold


def mask_to_image(mask):
    return Image.fromarray((mask * 255).astype(np.uint8))


def predict_images(model_path, input_files, output_files=None,
                   scale_factor=0.5, mask_threshold=0.5, visualize=False,
                   n_channels=3, n_classes=1, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device: {device}')

    # 初始化网络
    net = UNet(n_channels=n_channels, n_classes=n_classes)
    net.to(device=device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    logging.info(f'Model {model_path} loaded.')

    # 输出文件名
    if output_files is None:
        output_files = []
        for f in input_files:
            pathsplit = os.path.splitext(f)
            output_files.append(f"{pathsplit[0]}_OUT{pathsplit[1]}")
    elif len(output_files) != len(input_files):
        raise ValueError("输入和输出文件数量不一致")

    # 循环预测
    for i, fn in enumerate(input_files):
        logging.info(f"Predicting image {fn} ...")
        img = Image.open(fn).convert('RGB')

        mask = predict_img(net, img, device, scale_factor=scale_factor, out_threshold=mask_threshold)

        # 保存结果
        out_fn = output_files[i]
        mask_img = mask_to_image(mask)
        mask_img.save(out_fn)
        logging.info(f"Mask saved to {out_fn}")

        # 可视化
        if visualize:
            plot_img_and_mask(img, mask)


# ============================
# 🔹 直接在代码中调用
# ============================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    model_file = r"checkpoints/CP_epoch5.pth"

    input_images = [
        r"D:\AI\dat\whubd\test\2_998.JPG",
        r"D:\AI\dat\whubd\test\2_999.JPG"
    ]

    output_masks = [
        r"D:\AI\dat\whubd\test\2_998_mask.png",
        r"D:\AI\dat\whubd\test\2_999_mask.png"
    ]

    predict_images(model_file, input_images, output_masks,
                   scale_factor=0.5, mask_threshold=0.5, visualize=True)
