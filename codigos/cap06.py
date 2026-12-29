# Código 6.1. Ordem dos canais em RGB e BGR
import cv2
import numpy as np
from skimage import data
from visao import mostrar, iou

rgb = data.coffee()                              # scikit-image usa RGB
cv2.imwrite("coffee.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
bgr = cv2.imread("coffee.png")                   # OpenCV lê em BGR

print("Pixel (200, 100) em RGB:", rgb[200, 100])
print("Pixel (200, 100) em BGR:", bgr[200, 100])
print("Inverter o eixo equivale a cvtColor?",
      np.array_equal(bgr[:, :, ::-1], cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

cinza_certo = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
cinza_trocado = cv2.cvtColor(bgr, cv2.COLOR_RGB2GRAY)
dif = np.abs(cinza_certo.astype(int) - cinza_trocado)
print(f"Erro no cinza pela troca de ordem: médio = {dif.mean():.2f}, "
      f"máximo = {dif.max()}")

mostrar([rgb, bgr], ["(a) Ordem correta", "(b) BGR exibido como RGB"],
        "fig6_1.png", colunas=2)
# Código 6.2. Conversão de cores conhecidas para HSV, Lab e YCrCb
cores = {"vermelho": (255, 0, 0), "verde": (0, 255, 0), "azul": (0, 0, 255),
         "amarelo": (255, 255, 0), "vinho": (128, 0, 0),
         "cinza": (128, 128, 128), "branco": (255, 255, 255)}

print(f"{'Cor':10s}{'RGB':>17s}{'HSV':>17s}{'Lab':>17s}{'YCrCb':>17s}")
for nome, cor in cores.items():
    px = np.array([[cor]], dtype=np.uint8)
    linha = [px, cv2.cvtColor(px, cv2.COLOR_RGB2HSV),
             cv2.cvtColor(px, cv2.COLOR_RGB2LAB),
             cv2.cvtColor(px, cv2.COLOR_RGB2YCrCb)]
    texto = "".join(f"{str(tuple(int(c) for c in v[0, 0])):>17s}"
                    for v in linha)
    print(f"{nome:10s}{texto}")
# Código 6.3. Separação dos canais de luminância e de crominância
H, S, V = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
L, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
R, G, B = cv2.split(rgb)


def corr(x, y):
    return np.corrcoef(x.ravel().astype(float), y.ravel().astype(float))[0, 1]


print(f"Correlação R-G = {corr(R, G):.3f}, G-B = {corr(G, B):.3f}, "
      f"R-B = {corr(R, B):.3f}")
print(f"Correlação L-a = {corr(L, a):.3f}, L-b = {corr(L, b):.3f}, "
      f"a-b = {corr(a, b):.3f}")

mostrar([H, S, V, L, a, b],
        ["(a) Matiz H", "(b) Saturação S", "(c) Valor V",
         "(d) Luminosidade L", "(e) Canal a", "(f) Canal b"], "fig6_2.png")
# Código 6.4. Balanço de branco por mundo cinza e por branco de referência
def aplicar_ganhos(img, ganhos):
    return np.clip(np.rint(img * np.array(ganhos)), 0, 255).astype(np.uint8)


def mundo_cinza(img):
    medias = img.reshape(-1, 3).mean(axis=0)
    return aplicar_ganhos(img, medias.mean() / medias)


def branco_de_referencia(img, percentil=99):
    topo = np.percentile(img.reshape(-1, 3), percentil, axis=0)
    return aplicar_ganhos(img, topo.max() / topo)


def delta_e(img_a, img_b):
    """Diferença média de cor no espaço Lab (CIE 1976)."""
    lab = [cv2.cvtColor(i.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
           for i in (img_a, img_b)]
    return np.linalg.norm(lab[0] - lab[1], axis=2).mean()


amarelada = aplicar_ganhos(rgb, (1.0, 0.85, 0.55))
candidatas = {"Dominante amarela": amarelada,
              "Mundo cinza": mundo_cinza(amarelada),
              "Branco de ref.": branco_de_referencia(amarelada)}
for nome, img in candidatas.items():
    print(f"{nome:18s}: médias RGB = {img.reshape(-1, 3).mean(0).round(1)}, "
          f"Delta E = {delta_e(rgb, img):5.2f}")

mostrar([rgb] + list(candidatas.values()),
        ["(a) Original", "(b) Dominante amarela", "(c) Mundo cinza",
         "(d) Branco de referência"], "fig6_3.png", colunas=2)
# Código 6.5. Segmentação por cor em RGB e em HSV sob iluminação variável
def cena(luz_minima):
    """Discos coloridos sobre fundo cinza com sombra progressiva."""
    img = np.full((240, 420, 3), 150, np.uint8)
    alvo = np.zeros((240, 420), np.uint8)
    paleta = [(200, 30, 40), (40, 160, 60), (40, 70, 190), (210, 180, 40)]
    for i in range(12):
        centro = (40 + 68 * (i % 6), 70 + 100 * (i // 6))
        cor = paleta[(i + i // 6) % 4]
        cv2.circle(img, centro, 26, cor, -1)
        if cor == paleta[0]:
            cv2.circle(alvo, centro, 26, 255, -1)
    luz = np.linspace(1.0, luz_minima, 420)[None, :, None]
    ruido = np.random.default_rng(1).normal(0, 4, img.shape)
    return np.clip(img * luz + ruido, 0, 255).astype(np.uint8), alvo


def segmentar_rgb(img):
    return cv2.inRange(img, (150, 0, 0), (255, 90, 90))


def segmentar_hsv(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    baixa = cv2.inRange(hsv, (0, 120, 30), (10, 255, 255))
    alta = cv2.inRange(hsv, (170, 120, 30), (180, 255, 255))
    return cv2.bitwise_or(baixa, alta)


print("Luz mínima   IoU em RGB   IoU em HSV")
for luz in [1.0, 0.8, 0.6, 0.4, 0.2]:
    img, alvo = cena(luz)
    print(f"{luz:10.1f}{iou(alvo, segmentar_rgb(img)):13.3f}"
          f"{iou(alvo, segmentar_hsv(img)):13.3f}")
    if luz == 0.4:
        mostrar([img, alvo, segmentar_rgb(img), segmentar_hsv(img)],
                ["(a) Cena com sombra", "(b) Gabarito dos discos vermelhos",
                 "(c) Limiares em RGB", "(d) Limiares em HSV"],
                "fig6_4.png", colunas=2)
