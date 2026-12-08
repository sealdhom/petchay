"""Pechay inpainting GAN: gated-conv U-Net generator + SN-PatchGAN discriminator."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedConv(nn.Module):
    """Gated convolution (DeepFill v2): a learned soft gate decides which features are valid."""
    def __init__(self, cin, cout, k=3, s=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout * 2, k, s, padding=d * (k - 1) // 2, dilation=d)
        self.act = act

    def forward(self, x):
        f, g = self.conv(x).chunk(2, dim=1)
        if self.act:
            f = F.elu(f)
        return f * torch.sigmoid(g)


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = nn.Sequential(GatedConv(cin + cskip, cout), GatedConv(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.block(torch.cat([x, skip], dim=1))


class Generator(nn.Module):
    """Input: image in [-1,1] (Bx3xHxW) and mask (Bx1xHxW, 1 = hole). Output: image in [-1,1].
    H and W must be multiples of 8."""
    def __init__(self, ch=32):
        super().__init__()
        self.e1 = nn.Sequential(GatedConv(4, ch, 5), GatedConv(ch, ch))
        self.e2 = nn.Sequential(GatedConv(ch, ch * 2, 3, 2), GatedConv(ch * 2, ch * 2))
        self.e3 = nn.Sequential(GatedConv(ch * 2, ch * 4, 3, 2), GatedConv(ch * 4, ch * 4))
        self.e4 = nn.Sequential(GatedConv(ch * 4, ch * 8, 3, 2), GatedConv(ch * 8, ch * 8))
        self.mid = nn.Sequential(*[GatedConv(ch * 8, ch * 8, 3, 1, d) for d in (2, 4, 8, 16)])
        self.u3 = Up(ch * 8, ch * 4, ch * 4)
        self.u2 = Up(ch * 4, ch * 2, ch * 2)
        self.u1 = Up(ch * 2, ch, ch)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, img, mask):
        x = torch.cat([img * (1 - mask), mask], dim=1)
        s1 = self.e1(x); s2 = self.e2(s1); s3 = self.e3(s2)
        y = self.mid(self.e4(s3))
        y = self.u1(self.u2(self.u3(y, s3), s2), s1)
        return torch.tanh(self.out(y))


class Discriminator(nn.Module):
    """SN-PatchGAN: scores overlapping patches; conditioned on the mask."""
    def __init__(self, ch=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        def blk(cin, cout, s):
            return [sn(nn.Conv2d(cin, cout, 4, s, 1)), nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*blk(4, ch, 2), *blk(ch, ch * 2, 2), *blk(ch * 2, ch * 4, 2),
                                 *blk(ch * 4, ch * 8, 1), sn(nn.Conv2d(ch * 8, 1, 4, 1, 1)))

    def forward(self, img, mask):
        return self.net(torch.cat([img, mask], dim=1))


def load_generator(weights_path, device='cpu', ch=32):
    G = Generator(ch).to(device)
    G.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    return G.eval()


@torch.no_grad()
def inpaint(G, img, mask):
    """img in [-1,1] Bx3xHxW, mask Bx1xHxW (1 = hole) -> composite (known pixels kept exactly)."""
    return G(img, mask) * mask + img * (1 - mask)