import os
import sys

site_packages = os.path.join(
    os.path.dirname(sys.executable),
    "Lib",
    "site-packages"
)

file_path = os.path.join(site_packages, "basicsr", "data", "degradations.py")

print("Procurando em:", file_path)

if os.path.exists(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    new_content = content.replace("functional_tensor", "functional")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    print("✅ Arquivo corrigido com sucesso!")
else:
    print("❌ Arquivo não encontrado.")
