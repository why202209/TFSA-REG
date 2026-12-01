import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F
import os
import cv2
from tqdm import tqdm

class ncc_loss(nn.Module):
    def __init__(self):
        super(ncc_loss, self).__init__()

    def compute_local_sums(self, I, J, filt, stride, padding, win):
        I2 = I * I
        J2 = J * J
        IJ = I * J

        I_sum = F.conv2d(I, filt, stride=stride, padding=padding)
        J_sum = F.conv2d(J, filt, stride=stride, padding=padding)
        I2_sum = F.conv2d(I2, filt, stride=stride, padding=padding)
        J2_sum = F.conv2d(J2, filt, stride=stride, padding=padding)
        IJ_sum = F.conv2d(IJ, filt, stride=stride, padding=padding)

        win_size = np.prod(win)
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        return I_var, J_var, cross

    def forward(self, I, J, win=[15]):
        ndims = len(list(I.size())) - 2
        assert ndims in [1, 2, 3], "volumes should be 1 to 3 dimensions. found: %d" % ndims

        if win is None:
            win = [9] * ndims
        else:
            win = win * ndims

        sum_filt = torch.ones([1, 1, *win]).cuda()

        pad_no = math.floor(win[0] / 2)

        if ndims == 1:
            stride = (1)
            padding = (pad_no)
        elif ndims == 2:
            stride = (1, 1)
            padding = (pad_no, pad_no)
        else:
            stride = (1, 1, 1)
            padding = (pad_no, pad_no, pad_no)

        I_var, J_var, cross = self.compute_local_sums(I, J, sum_filt, stride, padding, win)

        # cc = cross * cross / (I_var * J_var + 1e-5)
        cc = torch.sum(cross) / torch.sqrt(torch.sum(I_var) * torch.sum(J_var))

        return -1 * torch.mean(cc)

class NMI:
    """
    NMI loss.
    """
    from scipy.stats import entropy

    def information(self, tensorA, bins=256):
        # 将 Tensor 转换为 NumPy 数组
        imageA = tensorA.squeeze().detach().cpu().numpy()  # 去掉 batch 维度并转换为 NumPy
        if imageA.max()<=1:
            imageA = (imageA*bins).astype('uint8')

        # 将图像展平为一维数组
        hist, x_edges = np.histogram(
            imageA.ravel(),  # 展平 imageA
            bins=bins,
            density=True
        )

        # 计算联合概率分布
        p_x = hist / np.sum(hist)  # 归一化

        # 计算互信息
        mi = np.sum(p_x * np.log2(p_x + 1e-10))  # 避免除以 0
        # print((p_xy).shape, p_x.shape, p_y.shape)

        return mi
    
    def cross_information(self, tensorA, tensorB, bins=256):
        """
        计算两个 Tensor 之间的互信息（Mutual Information, MI）。

        参数:
            tensorA (torch.Tensor): 第一个 Tensor，形状为 (1, H, W)。
            tensorB (torch.Tensor): 第二个 Tensor，形状为 (1, H, W)。
            bins (int): 直方图的 bin 数量，默认为 256。

        返回:
            mi (float): 两个 Tensor 之间的互信息值。
        """
        # 将 Tensor 转换为 NumPy 数组
        imageA = tensorA.squeeze().detach().cpu().numpy()  # 去掉 batch 维度并转换为 NumPy
        imageB = tensorB.squeeze().detach().cpu().numpy()  # 去掉 batch 维度并转换为 NumPy
        if imageA.max()<=1:
            imageA = (imageA*bins).astype('uint8')
            imageB = (imageB*bins).astype('uint8')

        # 将图像展平为一维数组
        hist_2d, x_edges, y_edges = np.histogram2d(
            imageA.ravel(),  # 展平 imageA
            imageB.ravel(),  # 展平 imageB
            bins=bins,
            density=True
        )

        # 计算联合概率分布
        p_xy = hist_2d / np.sum(hist_2d)  # 归一化

        # 计算互信息
        mi = np.sum(p_xy * np.log2(p_xy + 1e-10))  # 避免除以 0
        # print((p_xy).shape, p_x.shape, p_y.shape)

        return mi

    def loss(self, y_true, y_pred):
        return torch.Tensor([self.information(y_true)+self.information(y_pred)-self.cross_information(y_true, y_pred)])

if __name__ == '__main__':
    image_path = "./data107"
    model_path = "./pretrained_model/ckpt.pt"
    out_path = "./doutput"
    index = 0

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config={
        "num":888,
        "h":192,
        "w":192,
    }


    temp_image=cv2.imread(f"{image_path}/{index}.jpg",0)
    
    temp_image=cv2.resize(temp_image,[config['h'],config['w']],interpolation=cv2.INTER_CUBIC)

    pred_image=cv2.imread(f"{out_path}/{index}.jpg",0)
    
    pred_image=cv2.resize(pred_image,[config['h'],config['w']],interpolation=cv2.INTER_CUBIC)
    
    #temp_image=cv2.resize(temp_image,[config['h'],config['w']],interpolation=cv2.INTER_CUBIC)
    #pred_image=pred_image[15:187,15:187]

    lncc=ncc_loss().to(device)

    nmi=NMI()

    mse=torch.nn.MSELoss()
    
    #print(pred_image.shape)

    t_i=torch.from_numpy(temp_image).to(device).unsqueeze(0).unsqueeze(0).float()
    p_i=torch.from_numpy(pred_image).to(device).unsqueeze(0).unsqueeze(0).float()

    lncc_loss=lncc(t_i,p_i)

    mse_loss=mse(t_i,p_i)/(255**2)#(config['h']*config['w'])

    nmi_loss=nmi.loss(t_i,p_i)

    print(f'MSE:{mse_loss} LNCC:{-lncc_loss}, NMI:{nmi_loss}')