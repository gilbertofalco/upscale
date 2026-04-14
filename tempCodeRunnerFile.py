import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# Importações seguras
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet 

# =========================
# CONFIGURAÇÕES
# =========================
PASTA_ENTRADA = r"C:\Users\gilbe\Downloads\VideoST\2901\ca0517"
PASTA_SAIDA = "imagens_upscale"
SCALE = 2 
MODELO = "RealESRGAN_x2plus.pth" 

# =========================
# SETUP DO MODELO
# =========================
os.makedirs(PASTA_SAIDA, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Dispositivo: {device}")

# Definição da rede via basicsr (mais estável)
model_net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=SCALE)

upsampler = RealESRGANer(
    scale=SCALE,
    model_path=MODELO,
    model=model_net,
    tile=400,
    half=True if torch.cuda.is_available() else False,
    device=device
)

# =========================
# PROCESSAMENTO
# =========================
arquivos = [f for f in os.listdir(PASTA_ENTRADA) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]

for arquivo in tqdm(arquivos, desc="Upscaling"):
    caminho_in = os.path.join(PASTA_ENTRADA, arquivo)
    caminho_out = os.path.join(PASTA_SAIDA, arquivo)
    
    try:
        img = Image.open(caminho_in).convert("RGB")
        img_array = np.array(img)[:, :, ::-1] # RGB para BGR
        
        output, _ = upsampler.enhance(img_array, outscale=SCALE)
        
        Image.fromarray(output[:, :, ::-1]).save(caminho_out, quality=95)
    except Exception as e:
        print(f"\n❌ Erro em {arquivo}: {e}")

print("\n✅ Concluído!")