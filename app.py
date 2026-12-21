import numpy as np
import streamlit as st
import torch
import torch.nn as nn

NZ, NGF, NC = 100, 64, 1


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(NZ, NGF * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(NGF * 4), nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 4, NGF * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF * 2), nn.ReLU(True),
            nn.ConvTranspose2d(NGF * 2, NGF, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF), nn.ReLU(True),
            nn.ConvTranspose2d(NGF, NC, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


@st.cache_resource
def load_generator():
    g = Generator()
    g.load_state_dict(torch.load("generator.pth", map_location="cpu"))
    g.eval()
    return g


def make_images(g, n, seed):
    gen = torch.Generator().manual_seed(int(seed))
    z = torch.randn(n, NZ, 1, 1, generator=gen)
    with torch.no_grad():
        imgs = g(z).squeeze(1).numpy()          # (n, 32, 32) in [-1, 1]
    return ((imgs + 1) / 2).clip(0, 1)


st.set_page_config(page_title="DCGAN Digit Generator", page_icon="🔢")
st.title("🔢 DCGAN Digit Generator")
st.write("Trained DCGAN generator (PyTorch) se naye handwritten digit images banayein.")

n = st.slider("Kitni images?", 4, 64, 16, step=4)
seed = st.number_input("Seed (same seed = same images)", 0, 99999, 42)

if st.button("Generate", type="primary") or "first" not in st.session_state:
    st.session_state["first"] = True
    imgs = make_images(load_generator(), n, seed)
    cols_per_row = 8 if n >= 16 else 4
    for i in range(0, n, cols_per_row):
        cols = st.columns(cols_per_row)
        for c, im in zip(cols, imgs[i:i + cols_per_row]):
            c.image(np.kron(im, np.ones((4, 4))), clamp=True)

with st.expander("Training ke dauran generated images"):
    st.image("generated_images.png")
