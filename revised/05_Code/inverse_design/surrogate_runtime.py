"""Inference architecture required to load the supplied full-data checkpoints."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

def adapt_first_conv_to_gray(conv: nn.Conv2d) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        1,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv

class FixedBoundaryOperators(nn.Module):
    """Fixed differential operators for pore boundary and curvature cues."""

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
        self.register_buffer("sobel", torch.stack([kx, ky]).unsqueeze(1))
        self.register_buffer("laplacian", lap.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grad = F.conv2d(x, self.sobel, padding=1)
        edge = torch.sqrt(grad[:, :1].square() + grad[:, 1:].square() + 1e-6)
        curve = F.conv2d(x, self.laplacian, padding=1).abs()
        return edge, curve

class BoundaryEnhancedInput(nn.Module):
    """A light physical prior module before the pretrained ConvNeXt stem.

    The module keeps the image single-channel, so pretrained ConvNeXt weights
    can still be used. Sobel edges highlight impedance/scattering interfaces,
    while the Laplacian response emphasizes local curvature and abrupt changes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.ops = FixedBoundaryOperators()
        self.fuse = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.gate = nn.Parameter(torch.tensor(0.05))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge, curve = self.ops(x)
        edge_n = edge / edge.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        curve_n = curve / curve.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        residual = self.fuse(torch.cat([x, edge_n, curve_n], dim=1))
        enhanced = x + torch.tanh(self.gate) * residual
        return enhanced, edge_n, curve_n

class GeometryDescriptor(nn.Module):
    """Differentiable global descriptors with direct physical interpretation."""

    def __init__(self) -> None:
        super().__init__()
        grid = torch.linspace(-1.0, 1.0, 128)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        self.register_buffer("xx", xx.clone().contiguous().view(1, 1, 128, 128))
        self.register_buffer("yy", yy.clone().contiguous().view(1, 1, 128, 128))
        self.register_buffer("rr", (xx.square() + yy.square()).sqrt().clone().contiguous().view(1, 1, 128, 128))

    def forward(self, x: torch.Tensor, edge: torch.Tensor, curve: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != 128 or x.shape[-2] != 128:
            x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
            edge = F.interpolate(edge, size=(128, 128), mode="bilinear", align_corners=False)
            curve = F.interpolate(curve, size=(128, 128), mode="bilinear", align_corners=False)

        void = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
        mass = void.mean(dim=(2, 3))
        denom = void.sum(dim=(2, 3)).clamp_min(1e-6)
        cx = (void * self.xx).sum(dim=(2, 3)) / denom
        cy = (void * self.yy).sum(dim=(2, 3)) / denom
        radial = (void * self.rr).sum(dim=(2, 3)) / denom
        edge_density = edge.mean(dim=(2, 3))
        curve_density = curve.mean(dim=(2, 3))
        compactness = edge_density.square() / mass.clamp_min(1e-4)
        return torch.cat([mass, edge_density, curve_density, cx, cy, radial, compactness], dim=1)

class PhysicsBoundaryConvNeXt(nn.Module):
    """ConvNeXt-Tiny with a physical boundary module for bandgap regression."""

    def __init__(
        self,
        pretrained: bool = True,
        dropout: float = 0.12,
        use_boundary_enhancement: bool = True,
        use_geometry_descriptors: bool = True,
    ) -> None:
        super().__init__()
        self.use_boundary_enhancement = use_boundary_enhancement
        self.use_geometry_descriptors = use_geometry_descriptors
        self.boundary = BoundaryEnhancedInput()
        self.descriptor = GeometryDescriptor()

        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = models.convnext_tiny(weights=weights)
        self.backbone.features[0][0] = adapt_first_conv_to_gray(self.backbone.features[0][0])
        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier = nn.Identity()
        self.norm = nn.LayerNorm(in_features)
        self.geom_norm = nn.LayerNorm(7) if use_geometry_descriptors else nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(in_features + (7 if use_geometry_descriptors else 0), 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_enh, edge, curve = self.boundary(x)
        backbone_input = x_enh if self.use_boundary_enhancement else x
        feat = self.backbone.features(backbone_input)
        feat = self.backbone.avgpool(feat).flatten(1)
        feat = self.norm(feat)
        if self.use_geometry_descriptors:
            geom = self.descriptor(x, edge, curve)
            feat = torch.cat([feat, self.geom_norm(geom)], dim=1)
        return self.head(feat)