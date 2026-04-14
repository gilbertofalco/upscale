import os
print(f"📂 O Python está procurando arquivos em: {os.getcwd()}")
print(f"📄 Arquivo de pesos existe? {os.path.exists('RealESRGAN_x2plus.pth')}")