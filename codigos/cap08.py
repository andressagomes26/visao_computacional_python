# Código 8.1. Limiar de Otsu calculado a partir do histograma
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from visao import carregar_xicara, iou, mostrar

moedas = data.coins()


def otsu(img):
    p = np.bincount(img.ravel(), minlength=256) / img.size
    niveis = np.arange(256)
    w0 = np.cumsum(p)                       # probabilidade da classe 0
    m = np.cumsum(p * niveis)               # média acumulada
    mg = m[-1]                              # média global
    with np.errstate(divide="ignore", invalid="ignore"):
        entre = (mg * w0 - m) ** 2 / (w0 * (1 - w0))
    entre = np.nan_to_num(entre)
    total = (p * (niveis - mg) ** 2).sum()
    k = int(entre.argmax())
    return k, entre, entre[k] / total


k, entre, separabilidade = otsu(moedas)
k_cv, mascara = cv2.threshold(moedas, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Limiar próprio :", k)
print("Limiar OpenCV  :", int(k_cv))
print(f"Separabilidade : {separabilidade:.3f}")

fig, eixos = plt.subplots(1, 3, figsize=(9.6, 2.9))
eixos[0].imshow(moedas, cmap="gray", vmin=0, vmax=255)
eixos[0].axis("off")
eixos[0].set_title("(a) Entrada", fontsize=10)
eixos[1].hist(moedas.ravel(), bins=128, range=(0, 256), color="gray")
eixos[1].axvline(k, color="black", linestyle="--")
eixos[1].set_xlabel("Nível de cinza")
eixos[1].set_title(f"(b) Histograma e limiar {k}", fontsize=10)
eixos[2].imshow(mascara, cmap="gray")
eixos[2].axis("off")
eixos[2].set_title("(c) Máscara", fontsize=10)
fig.tight_layout()
fig.savefig("fig8_1.png", dpi=200)
# Código 8.2. Limiarização global e adaptativa sob luz desigual
def pagina_com_sombra():
    pagina = np.full((300, 560), 235, np.uint8)
    for i, frase in enumerate(["Limiarizacao global e local",
                               "Crescimento de regioes",
                               "Divisores de aguas",
                               "Contornos e descritores"]):
        cv2.putText(pagina, frase, (25, 60 + 65 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, 40, 2, cv2.LINE_AA)
    gabarito = np.where(pagina < 140, 255, 0).astype(np.uint8)
    luz = np.linspace(1.0, 0.25, 560)[None, :]
    ruido = np.random.default_rng(0).normal(0, 3, pagina.shape)
    return np.clip(pagina * luz + ruido, 0, 255).astype(np.uint8), gabarito


pagina, gabarito = pagina_com_sombra()
_, global_ = cv2.threshold(pagina, 0, 255,
                           cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
resultados = {"Otsu global": global_}
for bloco, C in [(11, 2), (31, 10), (31, 20), (101, 10)]:
    resultados[f"Adaptativo {bloco}, C={C}"] = cv2.adaptiveThreshold(
        pagina, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, bloco, C)

for nome, m in resultados.items():
    print(f"{nome:22s}: IoU = {iou(gabarito, m):.3f}")

mostrar([pagina, global_, resultados["Adaptativo 11, C=2"],
         resultados["Adaptativo 31, C=10"]],
        ["(a) Entrada", "(b) Otsu global", "(c) Adaptativo, bloco 11, C = 2",
         "(d) Adaptativo, bloco 31, C = 10"], "fig8_2.png", colunas=2)
# Código 8.3. Crescimento de regiões a partir de uma semente
from collections import deque


def crescer(img, semente, tolerancia):
    """Agrega vizinhos com nível próximo da média atual da região."""
    f = img.astype(np.float64)
    regiao = np.zeros(img.shape, dtype=bool)
    regiao[semente] = True
    soma, n = f[semente], 1
    fila = deque([semente])
    while fila:
        y, x = fila.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            q = (y + dy, x + dx)
            if (0 <= q[0] < img.shape[0] and 0 <= q[1] < img.shape[1]
                    and not regiao[q] and abs(f[q] - soma / n) <= tolerancia):
                regiao[q] = True
                soma, n = soma + f[q], n + 1
                fila.append(q)
    return regiao


xicara = carregar_xicara()
suave = cv2.GaussianBlur(xicara, (0, 0), 1.0)
semente = (150, 200)                        # ponto no interior da xícara
paineis = []
for tolerancia in [20, 45, 60, 120]:
    m = crescer(suave, semente, tolerancia)
    print(f"Tolerância {tolerancia:3d}: {m.sum():6d} pixels, "
          f"média = {suave[m].mean():6.2f}")
    paineis.append(np.where(m, 255, suave // 2).astype(np.uint8))

mostrar([xicara] + [paineis[i] for i in (1, 3)],
        ["(a) Entrada", "(b) Tolerância 45", "(c) Tolerância 120"],
        "fig8_3.png")
# Código 8.4. Separação de objetos encostados por watershed
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

rng = np.random.default_rng(5)
graos = np.zeros((300, 450), np.uint8)
centros = [(60, 60), (112, 75), (85, 118), (220, 70), (270, 92), (380, 80),
           (75, 220), (128, 235), (240, 215), (286, 240), (256, 180),
           (385, 215), (400, 160)]
for c in centros:
    cv2.circle(graos, c, int(rng.integers(26, 31)), 255, -1)

simples = cv2.connectedComponents(graos)[0] - 1
distancia = ndi.distance_transform_edt(graos)


def separar(distancia, mascara, separacao):
    picos = peak_local_max(distancia, min_distance=separacao,
                           labels=(mascara > 0).astype(int))
    marcadores = np.zeros(mascara.shape, int)
    marcadores[tuple(picos.T)] = np.arange(1, len(picos) + 1)
    return watershed(-distancia, marcadores, mask=mascara > 0)


print("Quantidade real de grãos:", len(centros))
print("Componentes conexas     :", simples)
for separacao in [1, 5, 15, 40]:
    rotulos = separar(distancia, graos, separacao)
    print(f"Watershed, separação {separacao:2d}: {rotulos.max()} regiões")

rotulos = separar(distancia, graos, 15)
linhas = graos.copy()
bordas = cv2.morphologyEx(rotulos.astype(np.uint8), cv2.MORPH_GRADIENT,
                          np.ones((3, 3), np.uint8))
linhas[(bordas > 0) & (graos > 0)] = 90
mostrar([graos, distancia, linhas],
        ["(a) Grãos encostados", "(b) Transformada da distância",
         "(c) Regiões separadas"], "fig8_4.png")
# Código 8.5. Contornos e descritores geométricos
formas = np.zeros((220, 760), np.uint8)
cv2.circle(formas, (90, 110), 70, 255, -1)
cv2.rectangle(formas, (190, 40), (330, 180), 255, -1)
cv2.fillPoly(formas, [np.array([[370, 180], [530, 180], [450, 40]])], 255)
ang = np.pi / 2 + np.arange(10) * np.pi / 5
raio = np.where(np.arange(10) % 2 == 0, 90, 38)
estrela = np.stack([650 + raio * np.cos(ang), 118 - raio * np.sin(ang)], 1)
cv2.fillPoly(formas, [estrela.round().astype(np.int32)], 255)

contornos, _ = cv2.findContours(formas, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_NONE)
contornos = sorted(contornos, key=lambda c: cv2.boundingRect(c)[0])

print("Forma      Área   Perímetro  Circularidade  Convexidade  Vértices")
painel = cv2.cvtColor(formas, cv2.COLOR_GRAY2RGB)
for nome, c in zip(["Círculo", "Quadrado", "Triângulo", "Estrela"],
                   contornos):
    area, per = cv2.contourArea(c), cv2.arcLength(c, True)
    circ = 4 * np.pi * area / per ** 2
    convexidade = area / cv2.contourArea(cv2.convexHull(c))
    vertices = len(cv2.approxPolyDP(c, 0.03 * per, True))
    print(f"{nome:10s}{area:7.0f}{per:10.1f}{circ:13.3f}{convexidade:14.3f}"
          f"{vertices:9d}")
    cv2.drawContours(painel, [cv2.convexHull(c)], -1, (220, 60, 40), 3)

mostrar([painel], ["Formas analisadas e respectivos fechos convexos"],
        "fig8_5.png", colunas=1, largura=7.5)
# Código 8.6. Invariância dos momentos de Hu a rotação e escala
def hu(m):
    h = cv2.HuMoments(cv2.moments(m, binaryImage=True)).ravel()
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)


tri = np.zeros((300, 300), np.uint8)
cv2.fillPoly(tri, [np.array([[90, 200], [220, 200], [120, 90]])], 255)
M = cv2.getRotationMatrix2D((150, 150), 40, 0.7)
girado = cv2.warpAffine(tri, M, (300, 300), flags=cv2.INTER_NEAREST)
elipse = np.zeros((300, 300), np.uint8)
cv2.ellipse(elipse, (150, 150), (90, 40), 0, 0, 360, 255, -1)

for nome, m in [("Triângulo", tri), ("Girado e reduzido", girado),
                ("Elipse", elipse)]:
    print(f"{nome:18s}:", np.round(hu(m)[:4], 2))
