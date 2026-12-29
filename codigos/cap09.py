# Código 9.1. Gradiente de Sobel, magnitude e direção
import cv2
import numpy as np
from skimage import data
from visao import carregar_xicara, mostrar

imagem = carregar_xicara()

rampa = np.tile(np.array([10, 10, 10, 90, 90, 90], np.float64), (5, 1))
gx = cv2.Sobel(rampa, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(rampa, cv2.CV_64F, 0, 1, ksize=3)
print("Degrau vertical de 80 níveis")
print("Linha central de gx:", gx[2].astype(int))
print("Linha central de gy:", gy[2].astype(int))


def gradiente(img, sigma=1.0):
    f = cv2.GaussianBlur(img.astype(np.float64), (0, 0), sigma)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    return gx, gy, np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))


gx, gy, magnitude, direcao = gradiente(imagem)
print("Mínimo de gx em float64      :", round(gx.min(), 1))
gx_uint8 = cv2.Sobel(imagem, cv2.CV_8U, 1, 0)
print("Mínimo de gx em uint8        :", gx_uint8.min())
print("Pixels com magnitude acima de 100: "
      f"{100 * (magnitude > 100).mean():.2f}%")


def exibir(m):
    return np.clip(np.abs(m) * 255 / np.percentile(np.abs(m), 99.5),
                   0, 255).astype(np.uint8)


mostrar([exibir(gx), exibir(gy), exibir(magnitude)],
        ["(a) Módulo de gx", "(b) Módulo de gy", "(c) Magnitude"],
        "fig9_1.png")
# Código 9.2. Detector de Canny e influência dos parâmetros
def canny(img, sigma, baixo, alto):
    suave = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.Canny(suave, baixo, alto, L2gradient=True)


print("Sigma   Baixo   Alto   Pixels de borda   Segmentos")
casos = [(0.8, 50, 150), (2.0, 50, 150), (2.0, 20, 60), (2.0, 100, 200),
         (4.0, 20, 60)]
mapas = {}
for sigma, baixo, alto in casos:
    e = canny(imagem, sigma, baixo, alto)
    segmentos = cv2.connectedComponents(e, connectivity=8)[0] - 1
    mapas[(sigma, baixo, alto)] = 255 - e
    print(f"{sigma:5.1f}{baixo:8d}{alto:7d}{(e > 0).sum():18d}{segmentos:12d}")

mostrar([mapas[c] for c in [(0.8, 50, 150), (2.0, 20, 60), (4.0, 20, 60)]],
        ["(a) sigma 0,8, limiares 50 e 150",
         "(b) sigma 2, limiares 20 e 60",
         "(c) sigma 4, limiares 20 e 60"], "fig9_2.png")
# Código 9.3. Detecção de cantos por Harris e por Shi-Tomasi
quadro = np.full((240, 320), 60, np.uint8)
cv2.rectangle(quadro, (50, 50), (130, 170), 200, -1)
cv2.fillPoly(quadro, [np.array([[190, 180], [290, 180], [240, 60]])], 160)
quadro = cv2.GaussianBlur(quadro, (0, 0), 1.0)


def tensor(img, sigma=1.5):
    gx, gy, _, _ = gradiente(img)
    return [cv2.GaussianBlur(p, (0, 0), sigma) for p in
            (gx * gx, gy * gy, gx * gy)]


a, b, c = tensor(quadro)
det, traco = a * b - c * c, a + b
harris = det - 0.04 * traco ** 2
raiz = np.sqrt(((a - b) / 2) ** 2 + c * c)
menor_autovalor = traco / 2 - raiz
maior_autovalor = traco / 2 + raiz

for nome, (y, x) in {"Região lisa": (20, 160), "Borda": (110, 50),
                     "Canto": (51, 51)}.items():
    print(f"{nome:12s}: autovalores = {maior_autovalor[y, x]:9.1f} e "
          f"{menor_autovalor[y, x]:8.1f}, R = {harris[y, x]:12.3g}")


def maximos(resposta, fracao=0.05, lado=9):
    topo = cv2.dilate(resposta, np.ones((lado, lado)))
    return np.argwhere((resposta == topo) &
                       (resposta > fracao * resposta.max()))


print("Cantos por Harris    :", len(maximos(harris)))
print("Cantos por Shi-Tomasi:", len(maximos(menor_autovalor)))
pontos = cv2.goodFeaturesToTrack(imagem, 200, 0.05, 10)
print("goodFeaturesToTrack na fotografia:", len(pontos))

painel = cv2.cvtColor(quadro, cv2.COLOR_GRAY2RGB)
for y, x in maximos(harris):
    cv2.circle(painel, (int(x), int(y)), 6, (220, 30, 30), 2)
foto = cv2.cvtColor(imagem, cv2.COLOR_GRAY2RGB)
for x, y in pontos.reshape(-1, 2):
    cv2.circle(foto, (int(x), int(y)), 5, (220, 30, 30), 2)
resposta = np.sign(harris) * np.abs(harris) ** 0.25
mostrar([painel, resposta, foto[110:350, 40:360]],
        ["(a) Cantos por Harris", "(b) Resposta R comprimida",
         "(c) Shi-Tomasi na fotografia"], "fig9_3.png")
# Código 9.4. Detecção de blobs por LoG em escala normalizada e por DoG
cena = np.full((200, 420), 40.0)
verdade = [(50, 6), (110, 10), (190, 16), (300, 26)]
yy, xx = np.mgrid[0:200, 0:420]
for cx, raio in verdade:
    cena[np.hypot(xx - cx, yy - 100) <= raio] = 200.0

sigmas = np.geomspace(3, 24, 25)


def log_normalizado(img, s):
    suave = cv2.GaussianBlur(img, (0, 0), s)
    return -s ** 2 * cv2.Laplacian(suave, cv2.CV_64F)


def dog(img, s, k=1.26):
    return -(cv2.GaussianBlur(img, (0, 0), k * s)
             - cv2.GaussianBlur(img, (0, 0), s)) / (k - 1)


pilha_log = np.array([log_normalizado(cena, s) for s in sigmas])
pilha_dog = np.array([dog(cena, s) for s in sigmas])
print("Raio real   Raio pelo LoG   Raio pelo DoG")
painel = cv2.cvtColor(cena.astype(np.uint8), cv2.COLOR_GRAY2RGB)
for cx, raio in verdade:
    r_log = np.sqrt(2) * sigmas[pilha_log[:, 100, cx].argmax()]
    r_dog = np.sqrt(2) * sigmas[pilha_dog[:, 100, cx].argmax()]
    print(f"{raio:9d}{r_log:16.1f}{r_dog:16.1f}")
    cv2.circle(painel, (cx, 100), int(round(r_log)) + 2, (220, 30, 30), 2)

mostrar([painel, pilha_log[2], pilha_log[20]],
        ["(a) Discos e raios estimados", "(b) LoG, escala fina",
         "(c) LoG, escala grossa"], "fig9_4.png")
print(f"Escalas exibidas na figura: {sigmas[2]:.1f} e {sigmas[20]:.1f}")
# Código 9.5. Correspondência entre imagens com SIFT, ORB e RANSAC
rgb = data.chelsea()
gato = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
h, w = gato.shape
origem = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
destino = np.float32([[60, 30], [410, 5], [430, 270], [20, 290]])
H_real = cv2.getPerspectiveTransform(origem, destino)
vista = cv2.warpPerspective(gato, H_real, (w, h), borderValue=128)
ruido = np.random.default_rng(0).normal(0, 6, vista.shape)
vista = np.clip(vista * 0.8 + 15 + ruido, 0, 255).astype(np.uint8)


def casar(detector, norma, razao=0.75):
    k1, d1 = detector.detectAndCompute(gato, None)
    k2, d2 = detector.detectAndCompute(vista, None)
    pares = cv2.BFMatcher(norma).knnMatch(d1, d2, k=2)
    bons = [m for m, n in pares if m.distance < razao * n.distance]
    p1 = np.float32([k1[m.queryIdx].pt for m in bons])
    p2 = np.float32([k2[m.trainIdx].pt for m in bons])
    H, dentro = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    proj = cv2.perspectiveTransform(origem[None], H)[0]
    erro = np.linalg.norm(proj - destino, axis=1).mean()
    return k1, k2, bons, dentro.ravel().astype(bool), erro


cv2.setRNGSeed(0)
print("Método   Pontos   Pares   Internos   Erro médio nos cantos")
for nome, det, norma in [("SIFT", cv2.SIFT_create(), cv2.NORM_L2),
                         ("ORB", cv2.ORB_create(1500), cv2.NORM_HAMMING)]:
    k1, k2, bons, dentro, erro = casar(det, norma)
    print(f"{nome:7s}{len(k1):8d}{len(bons):8d}{dentro.sum():11d}"
          f"{erro:15.2f} pixels")
    if nome == "SIFT":
        escolhidos = [m for m, ok in zip(bons, dentro) if ok][::12]
        painel = cv2.drawMatches(gato, k1, vista, k2, escolhidos, None,
                                 matchColor=(220, 60, 30), flags=2)

mostrar([painel], ["Pares internos ao modelo, um a cada doze"],
        "fig9_5.png", colunas=1, largura=8.0)
