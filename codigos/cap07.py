# Código 7.1. Erosão e dilatação em uma matriz pequena
import cv2
import numpy as np
from skimage import data
from visao import mostrar, iou

A = np.array([[0, 0, 0, 0, 0, 0, 0, 0],
              [0, 1, 1, 1, 1, 0, 0, 0],
              [0, 1, 1, 1, 1, 0, 1, 0],
              [0, 1, 1, 1, 1, 0, 0, 0],
              [0, 1, 1, 1, 1, 1, 1, 0],
              [0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)
B = np.ones((3, 3), np.uint8)


def desenhar(m):
    return "\n".join(" ".join("#" if p else "." for p in linha) for linha in m)


erodida, dilatada = cv2.erode(A, B), cv2.dilate(A, B)
abertura = cv2.dilate(erodida, B)
for nome, m in [("Entrada", A), ("Erosão", erodida), ("Dilatação", dilatada),
                ("Abertura", abertura)]:
    print(f"{nome} ({m.sum()} pixels)")
    print(desenhar(m))

print("Dualidade verificada?",
      np.array_equal(1 - cv2.erode(A, B), cv2.dilate(1 - A, B)))
# Código 7.2. Abertura e fechamento na limpeza de uma máscara ruidosa
cavalo = (~data.horse()).astype(np.uint8) * 255
rng = np.random.default_rng(3)
u = cv2.resize(rng.random((164, 200)), (400, 328),
               interpolation=cv2.INTER_NEAREST)      # grãos de 2 x 2 pixels
ruidosa = cavalo.copy()
ruidosa[u < 0.04] = 0
ruidosa[u > 0.96] = 255

elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
aberta = cv2.morphologyEx(ruidosa, cv2.MORPH_OPEN, elem)
fechada = cv2.morphologyEx(ruidosa, cv2.MORPH_CLOSE, elem)
abre_fecha = cv2.morphologyEx(aberta, cv2.MORPH_CLOSE, elem)
fecha_abre = cv2.morphologyEx(fechada, cv2.MORPH_OPEN, elem)


def componentes(m):
    return cv2.connectedComponents(m)[0] - 1


for nome, m in [("Ruidosa", ruidosa), ("Abertura", aberta),
                ("Fechamento", fechada), ("Abre e fecha", abre_fecha),
                ("Fecha e abre", fecha_abre)]:
    print(f"{nome:13s}: IoU = {iou(cavalo, m):.3f}, objetos = "
          f"{componentes(m):4d}, buracos e fundo = {componentes(255 - m):4d}")

mostrar([cavalo, ruidosa, aberta, fechada, abre_fecha, fecha_abre],
        ["(a) Gabarito", "(b) Ruidosa", "(c) Abertura", "(d) Fechamento",
         "(e) Abertura e fechamento", "(f) Fechamento e abertura"],
        "fig7_1.png")
# Código 7.3. Limpeza por filtro de área e preenchimento de buracos
def remover_pequenos(mascara, area_minima):
    _, rotulos, dados, _ = cv2.connectedComponentsWithStats(mascara)
    grandes = dados[:, cv2.CC_STAT_AREA] >= area_minima
    grandes[0] = False                               # rótulo 0 é o fundo
    return np.where(grandes[rotulos], 255, 0).astype(np.uint8)


def preencher_buracos(mascara, area_maxima=None):
    """Preenche buracos internos, todos ou apenas os pequenos."""
    ampliada = cv2.copyMakeBorder(mascara, 1, 1, 1, 1,
                                  cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(ampliada, None, (0, 0), 128)       # marca o fundo externo
    buracos = np.where(ampliada == 0, 255, 0).astype(np.uint8)[1:-1, 1:-1]
    if area_maxima is not None:
        buracos = cv2.subtract(buracos, remover_pequenos(buracos, area_maxima))
    return cv2.bitwise_or(mascara, buracos)


so_objeto = remover_pequenos(fecha_abre, 500)
total = preencher_buracos(so_objeto)
limpa = preencher_buracos(so_objeto, area_maxima=100)
print("Buracos legítimos no gabarito:", componentes(255 - cavalo) - 1)
for nome, m in [("Fecha e abre", fecha_abre), ("Filtro de área", so_objeto),
                ("Todos os buracos", total), ("Buracos até 100", limpa)]:
    print(f"{nome:17s}: IoU = {iou(cavalo, m):.3f}, "
          f"objetos = {componentes(m)}")
# Código 7.4. Granulometria por aberturas sucessivas
import matplotlib.pyplot as plt

discos = np.zeros((300, 500), np.uint8)
posicoes = [(40 + 60 * i, 40) for i in range(8)]
for c in posicoes:
    cv2.circle(discos, c, 8, 255, -1)
for c in [(60 + 90 * i, 120) for i in range(5)]:
    cv2.circle(discos, c, 18, 255, -1)
for c in [(80 + 150 * i, 230) for i in range(3)]:
    cv2.circle(discos, c, 34, 255, -1)

raios = np.arange(0, 42, 2)
areas = []
for raio in raios:
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (2 * int(raio) + 1, 2 * int(raio) + 1))
    aberta_r = cv2.morphologyEx(discos, cv2.MORPH_OPEN, e)
    areas.append((aberta_r > 0).sum())
perda = -np.diff(areas) / areas[0] * 100
for raio, p in zip(raios[1:], perda):
    if p > 5:
        print(f"Entre os raios {raio - 2:2d} e {raio:2d}: "
              f"perda de {p:4.1f}% da área total")

fig, eixos = plt.subplots(1, 2, figsize=(9.0, 3.2))
eixos[0].imshow(discos, cmap="gray")
eixos[0].set_title("(a) Discos de raio 8, 18 e 34", fontsize=10)
eixos[0].axis("off")
eixos[1].bar(raios[1:], perda, width=1.6, color="black")
eixos[1].set_title("(b) Espectro de tamanhos", fontsize=10)
eixos[1].set_xlabel("Raio do elemento estruturante (pixels)")
eixos[1].set_ylabel("Área removida (%)")
fig.tight_layout()
fig.savefig("fig7_2.png", dpi=200)
# Código 7.5. Gradiente morfológico e transformações top-hat e bottom-hat
luz = np.linspace(1.0, 0.45, 384)[None, :]
moedas = np.rint(data.coins() * luz).astype(np.uint8)
elem3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
elem71 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))

gradiente = cv2.morphologyEx(moedas, cv2.MORPH_GRADIENT, elem3)
tophat = cv2.morphologyEx(moedas, cv2.MORPH_TOPHAT, elem71)
bottomhat = cv2.morphologyEx(moedas, cv2.MORPH_BLACKHAT, elem3)

t0, m0 = cv2.threshold(moedas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
t1, m1 = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
m0 = remover_pequenos(preencher_buracos(m0), 200)
m1 = remover_pequenos(preencher_buracos(m1), 200)
print(f"Otsu direto          : limiar = {t0:.0f}, objetos = {componentes(m0)}")
print(f"Otsu após o top-hat  : limiar = {t1:.0f}, objetos = {componentes(m1)}")
print("Gradiente é dilatação menos erosão?",
      np.array_equal(gradiente,
                     cv2.dilate(moedas, elem3) - cv2.erode(moedas, elem3)))

mostrar([moedas, cv2.convertScaleAbs(gradiente, alpha=2), tophat,
         cv2.convertScaleAbs(bottomhat, alpha=4), m0, m1],
        ["(a) Moedas com sombra", "(b) Gradiente", "(c) Top-hat",
         "(d) Bottom-hat", "(e) Otsu direto", "(f) Otsu após top-hat"],
        "fig7_3.png")
# Código 7.6. Esqueletização e contagem de extremidades
from skimage.morphology import skeletonize
from scipy import ndimage as ndi


def extremidades(esq):
    """Pixels do esqueleto que têm exatamente um vizinho."""
    vizinhos = ndi.convolve(esq.astype(int), np.ones((3, 3), int),
                            mode="constant") - esq
    return esq & (vizinhos == 1)


casos = {"Gabarito": cavalo, "Máscara limpa": limpa,
         "Limpa e suavizada": cv2.threshold(
             cv2.GaussianBlur(limpa, (0, 0), 3), 127, 255,
             cv2.THRESH_BINARY)[1]}
esqueletos = []
for nome, m in casos.items():
    esq = skeletonize(m > 0)
    print(f"{nome:18s}: área = {(m > 0).sum():5d}, esqueleto = "
          f"{esq.sum():4d} pixels, extremidades = {extremidades(esq).sum():3d}")
    painel = np.where(m > 0, 200, 255).astype(np.uint8)
    painel[cv2.dilate(esq.astype(np.uint8), elem3) > 0] = 0
    esqueletos.append(painel)

mostrar(esqueletos, ["(a) Gabarito", "(b) Máscara limpa",
                     "(c) Limpa e suavizada"], "fig7_4.png")
