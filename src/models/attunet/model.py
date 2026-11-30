import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_weights(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)


class UnetConv2(nn.Module):
    """2D counterpart of Attention-Gated-Networks models.networks.utils.unetConv2."""

    def __init__(self, in_size, out_size, is_batchnorm=True):
        super().__init__()
        if is_batchnorm:
            self.conv1 = nn.Sequential(nn.Conv2d(in_size, out_size, 3, 1, 1),
                                       nn.BatchNorm2d(out_size), nn.ReLU(inplace=True))
            self.conv2 = nn.Sequential(nn.Conv2d(out_size, out_size, 3, 1, 1),
                                       nn.BatchNorm2d(out_size), nn.ReLU(inplace=True))
        else:
            self.conv1 = nn.Sequential(nn.Conv2d(in_size, out_size, 3, 1, 1), nn.ReLU(inplace=True))
            self.conv2 = nn.Sequential(nn.Conv2d(out_size, out_size, 3, 1, 1), nn.ReLU(inplace=True))
        self.apply(_init_weights)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class UnetUp2(nn.Module):
    """Adapted from Attention-Gated-Networks unetUp."""

    def __init__(self, in_size, out_size, is_deconv=True, is_batchnorm=True):
        super().__init__()
        self.conv = UnetConv2(in_size, out_size, is_batchnorm)
        if is_deconv:
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2)
        else:
            self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                    nn.Conv2d(in_size, out_size, kernel_size=1))
        self.apply(_init_weights)

    def forward(self, skip, x):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UnetGridGatingSignal2(nn.Module):
    def __init__(self, in_size, out_size, kernel_size=1, is_batchnorm=True):
        super().__init__()
        if is_batchnorm:
            self.conv = nn.Sequential(nn.Conv2d(in_size, out_size, kernel_size, 1, 0),
                                      nn.BatchNorm2d(out_size), nn.ReLU(inplace=True))
        else:
            self.conv = nn.Sequential(nn.Conv2d(in_size, out_size, kernel_size, 1, 0), nn.ReLU(inplace=True))
        self.apply(_init_weights)

    def forward(self, x):
        return self.conv(x)


class GridAttentionBlock2D(nn.Module):
    """Ported from Attention-Gated-Networks GridAttentionBlockND for dimension=2."""

    def __init__(self, in_channels, gating_channels, inter_channels=None, mode="concatenation",
                 sub_sample_factor=(2, 2)):
        super().__init__()
        if mode != "concatenation":
            raise ValueError("Only concatenation mode is used for AttUNet.")
        self.in_channels = in_channels
        self.gating_channels = gating_channels
        self.inter_channels = inter_channels or max(in_channels // 2, 1)
        self.theta = nn.Conv2d(in_channels, self.inter_channels, kernel_size=sub_sample_factor,
                               stride=sub_sample_factor, padding=0, bias=False)
        self.phi = nn.Conv2d(gating_channels, self.inter_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.psi = nn.Conv2d(self.inter_channels, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.W = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0),
                               nn.BatchNorm2d(in_channels))
        self.apply(_init_weights)

    def forward(self, x, g):
        input_size = x.size()
        theta_x = self.theta(x)
        phi_g = F.interpolate(self.phi(g), size=theta_x.shape[2:], mode="bilinear", align_corners=False)
        f = F.relu(theta_x + phi_g, inplace=True)
        sigm_psi_f = torch.sigmoid(self.psi(f))
        sigm_psi_f = F.interpolate(sigm_psi_f, size=input_size[2:], mode="bilinear", align_corners=False)
        y = sigm_psi_f.expand_as(x) * x
        return self.W(y), sigm_psi_f


class AttUNet(nn.Module):
    """2D grid-attention U-Net adapted from Attention-Gated-Networks."""

    def __init__(self, input_channels=3, out_channels=1, feature_scale=1, is_deconv=True,
                 nonlocal_mode="concatenation", attention_dsample=(2, 2), is_batchnorm=True):
        super().__init__()
        filters = [64, 128, 256, 512, 1024]
        filters = [int(x / feature_scale) for x in filters]
        self.conv1 = UnetConv2(input_channels, filters[0], is_batchnorm)
        self.maxpool1 = nn.MaxPool2d(2)
        self.conv2 = UnetConv2(filters[0], filters[1], is_batchnorm)
        self.maxpool2 = nn.MaxPool2d(2)
        self.conv3 = UnetConv2(filters[1], filters[2], is_batchnorm)
        self.maxpool3 = nn.MaxPool2d(2)
        self.conv4 = UnetConv2(filters[2], filters[3], is_batchnorm)
        self.maxpool4 = nn.MaxPool2d(2)
        self.center = UnetConv2(filters[3], filters[4], is_batchnorm)
        self.gating = UnetGridGatingSignal2(filters[4], filters[3], kernel_size=1, is_batchnorm=is_batchnorm)
        self.attentionblock2 = GridAttentionBlock2D(filters[1], filters[3], inter_channels=filters[1],
                                                    sub_sample_factor=attention_dsample, mode=nonlocal_mode)
        self.attentionblock3 = GridAttentionBlock2D(filters[2], filters[3], inter_channels=filters[2],
                                                    sub_sample_factor=attention_dsample, mode=nonlocal_mode)
        self.attentionblock4 = GridAttentionBlock2D(filters[3], filters[3], inter_channels=filters[3],
                                                    sub_sample_factor=attention_dsample, mode=nonlocal_mode)
        self.up_concat4 = UnetUp2(filters[4], filters[3], is_deconv, is_batchnorm)
        self.up_concat3 = UnetUp2(filters[3], filters[2], is_deconv, is_batchnorm)
        self.up_concat2 = UnetUp2(filters[2], filters[1], is_deconv, is_batchnorm)
        self.up_concat1 = UnetUp2(filters[1], filters[0], is_deconv, is_batchnorm)
        self.final = nn.Conv2d(filters[0], out_channels, 1)
        self.apply(_init_weights)

    def forward(self, x):
        input_size = x.shape[-2:]
        conv1 = self.conv1(x)
        maxpool1 = self.maxpool1(conv1)
        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)
        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)
        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)
        center = self.center(maxpool4)
        gating = self.gating(center)
        g_conv4, _ = self.attentionblock4(conv4, gating)
        g_conv3, _ = self.attentionblock3(conv3, gating)
        g_conv2, _ = self.attentionblock2(conv2, gating)
        up4 = self.up_concat4(g_conv4, center)
        up3 = self.up_concat3(g_conv3, up4)
        up2 = self.up_concat2(g_conv2, up3)
        up1 = self.up_concat1(conv1, up2)
        out = self.final(up1)
        if out.shape[-2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
        return out
