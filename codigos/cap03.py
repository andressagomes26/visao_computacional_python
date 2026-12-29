# Código 3.1. Correlação e convolução aplicadas a um impulso
import cv2
import numpy as np
from scipy import ndimage as ndi
from visao import carregar_xicara, mostrar, psnr

impulso = np.zeros((5, 5), dtype=np.float64)
impulso[2, 2] = 1.0
nucleo = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]], dtype=np.float64)

correlacao = cv2.filter2D(impulso, -1, nucleo,
                          borderType=cv2.BORDER_CONSTANT)
convolucao = ndi.convolve(impulso, nucleo, mode="constant")
via_opencv = cv2.filter2D(impulso, -1, cv2.flip(nucleo, -1),
                          borderType=cv2.BORDER_CONSTANT)

print("Correlação (cv2.filter2D):")
print(correlacao[1:4, 1:4].astype(int))
print("Convolução (scipy.ndimage.convolve):")
print(convolucao[1:4, 1:4].astype(int))
print("filter2D com núcleo rebatido equivale à convolução?",
      np.array_equal(via_opencv, convolucao))
# Código 3.2. Implementação didática da correlação com borda explícita
def correlacionar(img, nucleo):
    """Correlação espacial com reflexão nas bordas."""
    a, b = nucleo.shape[0] // 2, nucleo.shape[1] // 2
    ampliada = np.pad(img.astype(np.float64), ((a, a), (b, b)),
                      mode="reflect")
    saida = np.zeros(img.shape, dtype=np.float64)
    for s in range(nucleo.shape[0]):
        for t in range(nucleo.shape[1]):
            saida += nucleo[s, t] * ampliada[s:s + img.shape[0],
                                             t:t + img.shape[1]]
    return saida


imagem = carregar_xicara()
teste = correlacionar(imagem, nucleo / nucleo.sum())
gabarito = cv2.filter2D(imagem.astype(np.float64), -1, nucleo / nucleo.sum())
print("Diferença máxima para o OpenCV:",
      f"{np.abs(teste - gabarito).max():.2e}")
# Código 3.3. Efeito das estratégias de preenchimento de borda
linha = np.array([[10, 20, 30, 40, 50]], dtype=np.uint8)
modos = {"CONSTANT": cv2.BORDER_CONSTANT, "REPLICATE": cv2.BORDER_REPLICATE,
         "REFLECT": cv2.BORDER_REFLECT, "REFLECT_101": cv2.BORDER_REFLECT_101,
         "WRAP": cv2.BORDER_WRAP}

constante = np.full((64, 64), 200, dtype=np.uint8)
for nome, modo in modos.items():
    ampliada = cv2.copyMakeBorder(linha, 0, 0, 2, 2, modo, value=0)
    if nome == "WRAP":
        canto = "não aceito"
    else:
        canto = cv2.blur(constante, (9, 9), borderType=modo)[0, 0]
    print(f"{nome:12s}{ampliada[0]}  canto após média: {canto}")
# Código 3.4. Comparação de filtros de suavização em dois tipos de ruído
rng = np.random.default_rng(0)

gauss = np.clip(imagem + rng.normal(0, 20, imagem.shape), 0, 255)
gauss = np.rint(gauss).astype(np.uint8)

impulsivo = imagem.copy()
sorteio = rng.random(imagem.shape)
impulsivo[sorteio < 0.05] = 0
impulsivo[sorteio > 0.95] = 255

filtros = {
    "Sem filtro": lambda f: f,
    "Média 5 x 5": lambda f: cv2.blur(f, (5, 5)),
    "Gaussiano s=1,2": lambda f: cv2.GaussianBlur(f, (0, 0), 1.2),
    "Mediana 5 x 5": lambda f: cv2.medianBlur(f, 5),
    "Bilateral": lambda f: cv2.bilateralFilter(f, 9, 50, 3),
}

print(f"{'Filtro':17s}{'Gaussiano':>12s}{'Sal e pimenta':>16s}")
resultados = {}
for nome, filtro in filtros.items():
    resultados[nome] = (filtro(gauss), filtro(impulsivo))
    print(f"{nome:17s}{psnr(imagem, resultados[nome][0]):9.2f} dB"
          f"{psnr(imagem, resultados[nome][1]):13.2f} dB")

r = (slice(120, 320), slice(120, 320))
mostrar([gauss[r]] + [resultados[n][0][r] for n in list(filtros)[1:]]
        + [imagem[r]],
        ["(a) Ruído gaussiano", "(b) Média", "(c) Gaussiano", "(d) Mediana",
         "(e) Bilateral", "(f) Original"], "fig3_1.png")
mostrar([impulsivo[r], resultados["Gaussiano s=1,2"][1][r],
         resultados["Mediana 5 x 5"][1][r]],
        ["(a) Sal e pimenta", "(b) Gaussiano", "(c) Mediana"], "fig3_2.png")
# Código 3.5. Separabilidade do filtro gaussiano
sigma = 3.0
raio = int(3 * sigma)
x = np.arange(-raio, raio + 1)
g1 = np.exp(-x ** 2 / (2 * sigma ** 2))
g1 /= g1.sum()
g2 = np.outer(g1, g1)

f = imagem.astype(np.float64)
direto = cv2.filter2D(f, -1, g2)
separado = cv2.sepFilter2D(f, -1, g1, g1)

n = len(g1)
print(f"Núcleo {n} x {n}, soma dos pesos = {g2.sum():.6f}")
print("Posto da matriz do núcleo:", np.linalg.matrix_rank(g2))
print(f"Multiplicações por pixel: {n * n} (direto) e {2 * n} (separado)")
print(f"Diferença máxima: {np.abs(direto - separado).max():.2e}")
# Código 3.6. Realce por Laplaciano e por máscara de nitidez
borrada = cv2.GaussianBlur(imagem, (0, 0), 1.5)
fb = borrada.astype(np.float64)

nucleo_lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
laplaciano = cv2.filter2D(fb, -1, nucleo_lap)
realce_lap = np.clip(fb - 2.0 * laplaciano, 0, 255).astype(np.uint8)


def nitidez(img, sigma=2.0, ganho=1.5):
    base = img.astype(np.float64)
    mascara = base - cv2.GaussianBlur(base, (0, 0), sigma)
    return np.clip(np.rint(base + ganho * mascara), 0, 255).astype(np.uint8)


realce_mask = nitidez(borrada)
excesso = nitidez(borrada, ganho=6.0)


def variancia_laplaciano(img):
    return cv2.Laplacian(img, cv2.CV_64F).var()


print(f"Original      : var. Laplaciano = {variancia_laplaciano(imagem):7.2f}")
for nome, img in [("Borrada", borrada), ("Laplaciano", realce_lap),
                  ("Máscara k=1,5", realce_mask),
                  ("Máscara k=6,0", excesso)]:
    print(f"{nome:14s}: var. Laplaciano = {variancia_laplaciano(img):7.2f}, "
          f"PSNR = {psnr(imagem, img):5.2f} dB")

mostrar([imagem[r], borrada[r], np.abs(laplaciano)[r], realce_lap[r],
         realce_mask[r], excesso[r]],
        ["(a) Original", "(b) Borrada", "(c) Módulo do Laplaciano",
         "(d) Realce por Laplaciano", "(e) Máscara, k = 1,5",
         "(f) Máscara, k = 6"], "fig3_3.png")
