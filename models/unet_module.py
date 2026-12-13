import torch
from torch import nn
from torch.nn import functional as F
from config import cfg
from .unet_module_y import ResBlock, TransposeConvBlock


class MSFTN(nn.Module):
    """Local MSFTN modulation conditioned on dose, mean, std and Laplacian variance."""

    def __init__(self, in_channels: int, d_dim: int = 1, hidden_dim: int = 64, drop_prob: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.d_dim = d_dim
        self.hidden_dim = hidden_dim

        self.d_fc1 = nn.Linear(d_dim, hidden_dim)
        self.d_fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.stat_norm = nn.LayerNorm(in_channels * 3)
        self.feat_fc1 = nn.Linear(in_channels * 3, hidden_dim)
        self.feat_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fuse_fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fuse_fc2 = nn.Linear(hidden_dim, in_channels * 2)
        lap_kernel = torch.tensor(
            [[0.0, 1.0, 0.0],
             [1.0, -4.0, 1.0],
             [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer('laplacian_kernel', lap_kernel)

        self.conv1x1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.norm = nn.InstanceNorm2d(in_channels)
        self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.dropout = nn.Dropout2d(drop_prob) if drop_prob > 0 else nn.Identity()
        nn.init.zeros_(self.fuse_fc2.weight)
        nn.init.zeros_(self.fuse_fc2.bias)

    @staticmethod
    def _spatial_var(x: torch.Tensor, dim: tuple) -> torch.Tensor:
        # Compute spatial variance in FP32 for numerical stability.
        xf = x.float()
        mean = xf.mean(dim=dim, keepdim=True)
        return ((xf - mean) ** 2).mean(dim=dim)

    def _spatial_std(self, x: torch.Tensor) -> torch.Tensor:
        var = self._spatial_var(x, dim=(2, 3)).clamp(min=0)
        return var.sqrt().to(dtype=x.dtype)

    def _laplacian_var(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        c = xf.shape[1]
        kernel = self.laplacian_kernel.to(dtype=xf.dtype).expand(c, 1, 3, 3)
        lap = F.conv2d(xf, kernel, padding=1, groups=c)
        var = self._spatial_var(lap, dim=(2, 3)).clamp(min=0)
        return var.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        if d.dim() == 1:
            d = d.unsqueeze(1)
        elif d.dim() == 0:
            d = d.unsqueeze(0).unsqueeze(0)

        x_hat = self.norm(self.conv1x1(x))

        d_out = F.relu(self.d_fc1(d))
        d_out = self.d_fc2(d_out)

        feat_mean = self.global_pool(x).squeeze(-1).squeeze(-1)
        feat_std = self._spatial_std(x)
        lap_var = self._laplacian_var(x)
        pool_vec = torch.cat([feat_mean, feat_std, lap_var], dim=1)
        pool_vec = self.stat_norm(pool_vec)
        feat_out = F.relu(self.feat_fc1(pool_vec))
        feat_out = self.feat_fc2(feat_out)

        fused = torch.cat([d_out, feat_out], dim=1)
        fused = F.relu(self.fuse_fc1(fused))
        gamma, beta = self.fuse_fc2(fused).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)

        output = x + x_hat * gamma + beta
        output = self.activation(output)
        output = self.dropout(output)

        return output


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 2D feature maps."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class MoE_FEM_Expert(nn.Module):
    """A lightweight convolutional expert for multi-scale U-Net features."""
    def __init__(self, channels: int, dilation: int, drop_prob: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            LayerNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            LayerNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(drop_prob) if drop_prob > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoE_FEM(nn.Module):
    """
    Dense soft-routed MoE-FEM block with dual output necks.

    Every expert processes every input.  The input-conditioned router assigns
    a normalized positive weight to each expert, and their weighted mixture is
    projected to:
    - high-res neck -> residual for d4
    - mid-res neck  -> residual for d3
    """
    def __init__(
        self,
        feature_channels,
        out_channels_high: int,
        out_channels_mid: int,
        expert_channels: int = None,
        num_experts: int = 4,
        temperature: float = 1.0,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("MoE-FEM routing temperature must be greater than zero.")
        self.num_experts = num_experts
        self.temperature = float(temperature)
        self.out_channels_high = out_channels_high
        self.out_channels_mid = out_channels_mid
        self.expert_channels = expert_channels or out_channels_high

        self.proj_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, self.expert_channels, kernel_size=1, bias=False),
                LayerNorm2d(self.expert_channels),
                nn.GELU(),
            )
            for in_channels in feature_channels
        ])

        fused_channels = self.expert_channels * len(feature_channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_channels, self.expert_channels, kernel_size=1, bias=False),
            LayerNorm2d(self.expert_channels),
            nn.GELU(),
        )

        self.router = nn.Linear(self.expert_channels, num_experts)
        dilations = [1, 2, 3, 4]
        self.experts = nn.ModuleList([
            MoE_FEM_Expert(self.expert_channels, dilations[idx % len(dilations)], drop_prob)
            for idx in range(num_experts)
        ])

        self.neck_high = nn.Sequential(
            LayerNorm2d(self.expert_channels),
            nn.Conv2d(self.expert_channels, out_channels_high, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_channels_high, out_channels_high, kernel_size=3, padding=1, bias=False),
        )
        self.neck_mid = nn.Sequential(
            LayerNorm2d(self.expert_channels),
            nn.Conv2d(self.expert_channels, self.expert_channels, kernel_size=3, stride=2, padding=1, bias=False),
            LayerNorm2d(self.expert_channels),
            nn.GELU(),
            nn.Conv2d(self.expert_channels, out_channels_mid, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_channels_mid, out_channels_mid, kernel_size=3, padding=1, bias=False),
        )

        self.beta_high_logit = nn.Parameter(torch.tensor(-2.0))
        self.beta_mid_logit = nn.Parameter(torch.tensor(-2.0))
        self.last_router_weights = None
        self.last_router_logits = None

    def _route_enhanced(self, e1, e2, e3, e4, bottleneck) -> torch.Tensor:
        features = [e1, e2, e3, e4, bottleneck]
        target_size = e1.shape[-2:]
        aligned_features = []

        for feature, proj in zip(features, self.proj_layers):
            feature = proj(feature)
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            aligned_features.append(feature)

        fused = self.fuse(torch.cat(aligned_features, dim=1))
        pooled = fused.flatten(2).mean(dim=2)
        logits = self.router(pooled)

        # All experts participate; FP32 Softmax improves mixed-precision stability.
        weights = F.softmax(logits.float() / self.temperature, dim=-1)
        weights = weights.to(dtype=logits.dtype)
        self.last_router_logits = logits.detach()
        self.last_router_weights = weights.detach()

        expert_outputs = torch.stack([expert(fused) for expert in self.experts], dim=1)
        weights = weights.view(weights.size(0), self.num_experts, 1, 1, 1)
        return (expert_outputs * weights).sum(dim=1)

    def forward(self, e1, e2, e3, e4, bottleneck):
        enhanced = self._route_enhanced(e1, e2, e3, e4, bottleneck)
        beta_high = torch.sigmoid(self.beta_high_logit)
        beta_mid = torch.sigmoid(self.beta_mid_logit)
        return beta_high * self.neck_high(enhanced), beta_mid * self.neck_mid(enhanced)


class Unet_A(nn.Module):
    """Residual U-Net with local MSFTN and dense MoE-FEM residual enhancement."""

    def __init__(
        self,
        in_chans: int = 1,
        out_chans: int = cfg.MODEL.OUTPUT_DIM,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
        d_dim: int = 1,
    ):
        super().__init__()

        assert num_pool_layers == 4, "Unet_A requires num_pool_layers=4."

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        self.d_dim = d_dim

        self.enc_conv1_a = ResBlock(in_chans, chans, drop_prob)
        self.enc_conv1_b = ResBlock(chans, chans, drop_prob)
        self.msftn_enc1 = MSFTN(chans, d_dim=d_dim, drop_prob=drop_prob)
        self.down1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv2_a = ResBlock(chans, chans * 2, drop_prob)
        self.enc_conv2_b = ResBlock(chans * 2, chans * 2, drop_prob)
        self.msftn_enc2 = MSFTN(chans * 2, d_dim=d_dim, drop_prob=drop_prob)
        self.down2 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv3_a = ResBlock(chans * 2, chans * 4, drop_prob)
        self.enc_conv3_b = ResBlock(chans * 4, chans * 4, drop_prob)
        self.msftn_enc3 = MSFTN(chans * 4, d_dim=d_dim, drop_prob=drop_prob)
        self.down3 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv4_a = ResBlock(chans * 4, chans * 8, drop_prob)
        self.enc_conv4_b = ResBlock(chans * 8, chans * 8, drop_prob)
        self.msftn_enc4 = MSFTN(chans * 8, d_dim=d_dim, drop_prob=drop_prob)
        self.down4 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.bottleneck_a = ResBlock(chans * 8, chans * 16, drop_prob)
        self.bottleneck_b = ResBlock(chans * 16, chans * 16, drop_prob)

        self.up1 = TransposeConvBlock(chans * 16, chans * 8)
        self.dec_conv1_a = ResBlock(chans * 16, chans * 8, drop_prob)
        self.dec_conv1_b = ResBlock(chans * 8, chans * 8, drop_prob)
        self.msftn_dec1 = MSFTN(chans * 8, d_dim=d_dim, drop_prob=drop_prob)

        self.up2 = TransposeConvBlock(chans * 8, chans * 4)
        self.dec_conv2_a = ResBlock(chans * 8, chans * 4, drop_prob)
        self.dec_conv2_b = ResBlock(chans * 4, chans * 4, drop_prob)
        self.msftn_dec2 = MSFTN(chans * 4, d_dim=d_dim, drop_prob=drop_prob)

        self.up3 = TransposeConvBlock(chans * 4, chans * 2)
        self.dec_conv3_a = ResBlock(chans * 4, chans * 2, drop_prob)
        self.dec_conv3_b = ResBlock(chans * 2, chans * 2, drop_prob)
        self.msftn_dec3 = MSFTN(chans * 2, d_dim=d_dim, drop_prob=drop_prob)

        self.up4 = TransposeConvBlock(chans * 2, chans)
        self.dec_conv4_a = ResBlock(chans * 2, chans, drop_prob)
        self.dec_conv4_b = ResBlock(chans, chans, drop_prob)
        self.msftn_dec4 = MSFTN(chans, d_dim=d_dim, drop_prob=drop_prob)
        self.moe_fem = MoE_FEM(
            feature_channels=[chans, chans * 2, chans * 4, chans * 8, chans * 16],
            out_channels_high=chans,
            out_channels_mid=chans * 2,
            expert_channels=chans,
            num_experts=4,
            temperature=1.0,
            drop_prob=drop_prob,
        )

        self.out_conv = nn.Conv2d(chans, self.out_chans, kernel_size=1, stride=1)
        self.out_act = nn.Sigmoid()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Accept legacy FTN/MoE-FEB parameter names without duplicating modules."""
        legacy_names = {
            **{f"ftn_enc{i}": f"msftn_enc{i}" for i in range(1, 5)},
            **{f"ftn_dec{i}": f"msftn_dec{i}" for i in range(1, 5)},
            "moe_feb": "moe_fem",
        }
        for old_name, new_name in legacy_names.items():
            old_prefix = prefix + old_name + "."
            new_prefix = prefix + new_name + "."
            for key in list(state_dict):
                if not key.startswith(old_prefix):
                    continue
                new_key = new_prefix + key[len(old_prefix):]
                if new_key in state_dict:
                    error_msgs.append(
                        f"Checkpoint contains both legacy and renamed keys: {key}, {new_key}"
                    )
                else:
                    state_dict[new_key] = state_dict[key]
                del state_dict[key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def forward(self, image: torch.Tensor, d: torch.Tensor = None) -> torch.Tensor:
        if d is None:
            d = torch.zeros(image.size(0), device=image.device, dtype=image.dtype)
        elif d.dim() == 0:
            d = d.unsqueeze(0).expand(image.size(0))
        elif d.size(0) != image.size(0):
            d = d.expand(image.size(0), -1) if d.dim() > 1 else d.expand(image.size(0))

        e11 = self.enc_conv1_b(self.enc_conv1_a(image))
        e1 = self.msftn_enc1(e11, d)
        x = self.down1(e1)

        e22 = self.enc_conv2_b(self.enc_conv2_a(x))
        e2 = self.msftn_enc2(e22, d)
        x = self.down2(e2)

        e33 = self.enc_conv3_b(self.enc_conv3_a(x))
        e3 = self.msftn_enc3(e33, d)
        x = self.down3(e3)

        e44 = self.enc_conv4_b(self.enc_conv4_a(x))
        e4 = self.msftn_enc4(e44, d)
        x = self.down4(e4)

        bottleneck = self.bottleneck_b(self.bottleneck_a(x))
        # MoE-FEM receives pre-MSFTN encoder features and the bottleneck.
        moe_fem_res_high, moe_fem_res_mid = self.moe_fem(e11, e22, e33, e44, bottleneck)

        d1 = self.up1(bottleneck)
        # Skip features are taken after encoder MSFTN, before decoder blocks.
        d1 = self._concat_and_pad(d1, e4)
        d1 = self.dec_conv1_b(self.dec_conv1_a(d1))
        d1 = self.msftn_dec1(d1, d)

        d2 = self.up2(d1)
        d2 = self._concat_and_pad(d2, e3)
        d2 = self.dec_conv2_b(self.dec_conv2_a(d2))
        d2 = self.msftn_dec2(d2, d)

        d3 = self.up3(d2)
        d3 = self._concat_and_pad(d3, e2)
        d3 = self.dec_conv3_b(self.dec_conv3_a(d3))
        d3 = self.msftn_dec3(d3, d)
        # Residuals are injected after decoder MSFTN at the mid/high resolutions.
        d3 = d3 + moe_fem_res_mid

        d4 = self.up4(d3)
        d4 = self._concat_and_pad(d4, e1)
        d4 = self.dec_conv4_b(self.dec_conv4_a(d4))
        d4 = self.msftn_dec4(d4, d)
        d4 = d4 + moe_fem_res_high

        out = self.out_conv(d4)
        out = self.out_act(out)
        return out

    @staticmethod
    def _concat_and_pad(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        padding = [0, 0, 0, 0]
        if up.shape[-1] != skip.shape[-1]:
            padding[1] = skip.shape[-1] - up.shape[-1]
        if up.shape[-2] != skip.shape[-2]:
            padding[3] = skip.shape[-2] - up.shape[-2]
        if sum(padding) != 0:
            up = F.pad(up, padding, mode="reflect")
        return torch.cat([up, skip], dim=1)


class EncoderDecoder(nn.Module):
    """Shared parameter container; personalized modules remain on clients."""

    def __init__(
        self,
        in_chans: int = 1,
        out_chans: int = cfg.MODEL.OUTPUT_DIM,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
    ):
        super().__init__()

        assert num_pool_layers == 4, "EncoderDecoder requires num_pool_layers=4."

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob

        self.enc_conv1_a = ResBlock(in_chans, chans, drop_prob)
        self.enc_conv1_b = ResBlock(chans, chans, drop_prob)
        self.down1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv2_a = ResBlock(chans, chans * 2, drop_prob)
        self.enc_conv2_b = ResBlock(chans * 2, chans * 2, drop_prob)
        self.down2 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv3_a = ResBlock(chans * 2, chans * 4, drop_prob)
        self.enc_conv3_b = ResBlock(chans * 4, chans * 4, drop_prob)
        self.down3 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv4_a = ResBlock(chans * 4, chans * 8, drop_prob)
        self.enc_conv4_b = ResBlock(chans * 8, chans * 8, drop_prob)
        self.down4 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.bottleneck_a = ResBlock(chans * 8, chans * 16, drop_prob)
        self.bottleneck_b = ResBlock(chans * 16, chans * 16, drop_prob)

        self.up1 = TransposeConvBlock(chans * 16, chans * 8)
        self.dec_conv1_a = ResBlock(chans * 16, chans * 8, drop_prob)
        self.dec_conv1_b = ResBlock(chans * 8, chans * 8, drop_prob)

        self.up2 = TransposeConvBlock(chans * 8, chans * 4)
        self.dec_conv2_a = ResBlock(chans * 8, chans * 4, drop_prob)
        self.dec_conv2_b = ResBlock(chans * 4, chans * 4, drop_prob)

        self.up3 = TransposeConvBlock(chans * 4, chans * 2)
        self.dec_conv3_a = ResBlock(chans * 4, chans * 2, drop_prob)
        self.dec_conv3_b = ResBlock(chans * 2, chans * 2, drop_prob)

        self.up4 = TransposeConvBlock(chans * 2, chans)
        self.dec_conv4_a = ResBlock(chans * 2, chans, drop_prob)
        self.dec_conv4_b = ResBlock(chans, chans, drop_prob)

        self.out_conv = nn.Conv2d(chans, self.out_chans, kernel_size=1, stride=1)
        self.out_act = nn.Sigmoid()

    @staticmethod
    def _concat_and_pad(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        padding = [0, 0, 0, 0]
        if up.shape[-1] != skip.shape[-1]:
            padding[1] = skip.shape[-1] - up.shape[-1]
        if up.shape[-2] != skip.shape[-2]:
            padding[3] = skip.shape[-2] - up.shape[-2]
        if sum(padding) != 0:
            up = F.pad(up, padding, mode="reflect")
        return torch.cat([up, skip], dim=1)


class Encoder(nn.Module):
    """Shared encoder used for encoder-only sharing and feature prototypes."""

    def __init__(
        self,
        in_chans: int = 1,
        out_chans: int = cfg.MODEL.OUTPUT_DIM,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
    ):
        super().__init__()

        assert num_pool_layers == 4, "Encoder requires num_pool_layers=4."

        self.in_chans = in_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob

        self.enc_conv1_a = ResBlock(in_chans, chans, drop_prob)
        self.enc_conv1_b = ResBlock(chans, chans, drop_prob)
        self.down1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv2_a = ResBlock(chans, chans * 2, drop_prob)
        self.enc_conv2_b = ResBlock(chans * 2, chans * 2, drop_prob)
        self.down2 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv3_a = ResBlock(chans * 2, chans * 4, drop_prob)
        self.enc_conv3_b = ResBlock(chans * 4, chans * 4, drop_prob)
        self.down3 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc_conv4_a = ResBlock(chans * 4, chans * 8, drop_prob)
        self.enc_conv4_b = ResBlock(chans * 8, chans * 8, drop_prob)
        self.down4 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.bottleneck_a = ResBlock(chans * 8, chans * 16, drop_prob)
        self.bottleneck_b = ResBlock(chans * 16, chans * 16, drop_prob)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.enc_conv1_b(self.enc_conv1_a(inp))
        x = self.down1(x)

        x = self.enc_conv2_b(self.enc_conv2_a(x))
        x = self.down2(x)

        x = self.enc_conv3_b(self.enc_conv3_a(x))
        x = self.down3(x)

        x = self.enc_conv4_b(self.enc_conv4_a(x))
        x = self.down4(x)

        x = self.bottleneck_b(self.bottleneck_a(x))
        return x
