# Código 1.2. Leitura e inspeção de uma imagem em tons de cinza
import cv2
import numpy as np
from skimage import data
from visao import carregar_xicara, mostrar

imagem = carregar_xicara()

print("Tipo do objeto :", type(imagem).__name__)
print("Dimensões      :", imagem.shape)
print("Tipo de dado   :", imagem.dtype)
print("Mínimo e máximo:", imagem.min(), imagem.max())
print("Memória        :", imagem.nbytes, "bytes")
print("Pixel (30, 200) :", imagem[30, 200])
print("Recorte 4 x 4 a partir de (30, 200):")
print(imagem[30:34, 200:204])
# Código 1.3. Redução da resolução espacial por fatores crescentes
def subamostrar(img, fator):
    """Reduz a imagem pela média de blocos e volta ao tamanho original."""
    h, w = img.shape
    menor = cv2.resize(img, (w // fator, h // fator),
                       interpolation=cv2.INTER_AREA)
    maior = cv2.resize(menor, (w, h), interpolation=cv2.INTER_NEAREST)
    return menor, maior


saidas, titulos = [imagem], ["(a) 384 x 384"]
for i, fator in enumerate([2, 4, 8, 16, 32]):
    menor, maior = subamostrar(imagem, fator)
    reqm = np.sqrt(np.mean((imagem.astype(float) - maior) ** 2))
    lado = menor.shape[0]
    print(f"Fator {fator:2d}: {lado:3d} x {lado:3d} pixels, "
          f"{menor.nbytes:6d} bytes, REQM = {reqm:5.2f}")
    saidas.append(maior)
    titulos.append(f"({'bcdef'[i]}) {lado} x {lado}")

mostrar(saidas, titulos, "fig1_1.png")
# Código 1.4. Quantização uniforme com número variável de bits
def quantizar(img, bits):
    """Reduz os níveis de cinza e usa o centro de cada intervalo."""
    passo = 256 // (2 ** bits)
    return (img // passo) * passo + passo // 2


saidas, titulos = [], []
for i, bits in enumerate([6, 4, 3, 2, 1]):
    q = quantizar(imagem, bits)
    reqm = np.sqrt(np.mean((imagem.astype(float) - q) ** 2))
    print(f"Bits = {bits}: {len(np.unique(q)):2d} níveis usados, "
          f"REQM = {reqm:5.2f}, teórico = {256 / 2**bits / np.sqrt(12):5.2f}")
    saidas.append(q)
    titulos.append(f"({'bcdef'[i]}) {bits} bit{'s' * (bits > 1)}")

mostrar([imagem] + saidas, ["(a) 8 bits"] + titulos, "fig1_2.png")
# Código 1.5. Organização da matriz na memória com strides, visões e cópias
colorida = data.coffee()
print("Cinza    :", imagem.shape, "strides =", imagem.strides)
print("Colorida :", colorida.shape, "strides =", colorida.strides)
print("Transposta:", imagem.T.shape, "strides =", imagem.T.strides)

pares = imagem[::2, ::2]
print("Uma linha a cada duas:", pares.shape, "strides =", pares.strides)
print("Compartilha memória com a original?", np.shares_memory(imagem, pares))

teste = imagem.copy()
visao_do_recorte = teste[0:2, 0:2]
visao_do_recorte[:] = 0
print("Original alterada pela visão:", teste[0, :4])

teste = imagem.copy()
copia_do_recorte = teste[0:2, 0:2].copy()
copia_do_recorte[:] = 0
print("Original preservada pela cópia:", teste[0, :4])
# Código 1.6. Estouro aritmético em uint8 e formas corretas de cálculo
a = np.array([[100, 200, 250]], dtype=np.uint8)
b = np.array([[100, 100, 100]], dtype=np.uint8)

print("NumPy a + b      :", a + b)
print("OpenCV add(a, b) :", cv2.add(a, b))
print("NumPy b - a      :", b - a)
print("OpenCV subtract  :", cv2.subtract(b, a))

media_errada = (a + b) // 2
media_certa = ((a.astype(np.float32) + b) / 2).round().astype(np.uint8)
print("Média incorreta  :", media_errada)
print("Média correta    :", media_certa)

fora = np.array([-20.0, 130.4, 300.0])
print("Conversão segura :", np.clip(np.rint(fora), 0, 255).astype(np.uint8))
# Código 1.7. Normalização para ponto flutuante e seus efeitos
from skimage.util import img_as_float32

f_certa = imagem.astype(np.float32) / 255.0
f_skimage = img_as_float32(imagem)
f_minmax = cv2.normalize(imagem, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)

escura = (imagem * 0.3).astype(np.uint8)
escura_minmax = cv2.normalize(escura, None, 0, 1, cv2.NORM_MINMAX,
                              cv2.CV_32F)

print("Divisão por 255  :", f_certa.dtype, round(float(f_certa.mean()), 4))
print("img_as_float32   :", f_skimage.dtype, round(float(f_skimage.mean()), 4))
print("Escura / 255     :", round(float((escura / 255.0).mean()), 4))
print("Escura min-max   :", round(float(escura_minmax.mean()), 4))
print("Memória uint8    :", imagem.nbytes, "bytes")
print("Memória float32  :", f_certa.nbytes, "bytes")
# Código 1.8. Gravação em disco com e sem perda
import os

print("Matriz em memória:", imagem.nbytes, "bytes")
cv2.imwrite("xicara.png", imagem)
lida = cv2.imread("xicara.png", cv2.IMREAD_GRAYSCALE)
print(f"PNG       : {os.path.getsize('xicara.png'):6d} bytes, "
      f"erro máximo = {np.abs(imagem.astype(int) - lida).max()}")

for qualidade in [95, 50, 10]:
    cv2.imwrite("xicara.jpg", imagem, [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    lida = cv2.imread("xicara.jpg", cv2.IMREAD_GRAYSCALE)
    erro = np.abs(imagem.astype(int) - lida)
    print(f"JPEG q={qualidade:2d}: {os.path.getsize('xicara.jpg'):6d} bytes, "
          f"erro máximo = {erro.max():3d}, erro médio = {erro.mean():.2f}")

inexistente = cv2.imread("arquivo_que_nao_existe.png")
print("Leitura de arquivo inexistente:", inexistente)
