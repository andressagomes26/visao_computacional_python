# Código 11.1. PSNR e SSIM diante de degradações com o mesmo erro quadrático
import cv2
import numpy as np
from skimage import data
from skimage.metrics import structural_similarity as ssim
from visao import carregar_xicara, iou, mostrar, psnr

imagem = carregar_xicara()
rng = np.random.default_rng(0)


def ajustar_eqm(gerar, alvo=200.0):
    """Busca binária da intensidade que produz o erro quadrático alvo."""
    inf, sup = 0.0, 1.0
    for _ in range(40):
        meio = (inf + sup) / 2
        img = np.clip(np.rint(gerar(meio)), 0, 255).astype(np.uint8)
        eqm = np.mean((imagem.astype(float) - img) ** 2)
        inf, sup = (meio, sup) if eqm < alvo else (inf, meio)
    return img


f = imagem.astype(np.float64)
base = rng.normal(0, 1, f.shape)
degradadas = {
    "Brilho": ajustar_eqm(lambda t: f + 60 * t),
    "Contraste": ajustar_eqm(lambda t: 128 + (f - 128) * (1 - t)),
    "Ruído": ajustar_eqm(lambda t: f + 60 * t * base),
    "Borramento": ajustar_eqm(
        lambda t: cv2.GaussianBlur(f, (0, 0), 0.1 + 12 * t)),
}
for nome, img in degradadas.items():
    eqm = np.mean((f - img) ** 2)
    print(f"{nome:11s}: EQM = {eqm:6.1f}, PSNR = {psnr(imagem, img):5.2f} dB, "
          f"SSIM = {ssim(imagem, img, data_range=255):.3f}")

r = (slice(80, 320), slice(80, 320))
mostrar([imagem[r]] + [i[r] for i in degradadas.values()],
        ["(a) Referência", "(b) Brilho", "(c) Contraste", "(d) Ruído",
         "(e) Borramento"], "fig11_1.png")
# Código 11.2. Métricas de segmentação e sensibilidade ao tamanho do objeto
def dice(a, b):
    a, b = a > 0, b > 0
    return 2 * np.logical_and(a, b).sum() / (a.sum() + b.sum())


def erro_de_borda(a, b):
    """Distância média simétrica entre os contornos, em pixels."""
    contornos = []
    for m in (a, b):
        c = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        borda = np.full(m.shape, 255, np.uint8)
        cv2.drawContours(borda, c, -1, 0, 1)
        contornos.append(borda)
    dist = [cv2.distanceTransform(c, cv2.DIST_L2, 5) for c in contornos]
    return (dist[0][contornos[1] == 0].mean()
            + dist[1][contornos[0] == 0].mean()) / 2


def disco(raio, dx=0):
    m = np.zeros((400, 400), np.uint8)
    cv2.circle(m, (200 + dx, 200), raio, 255, -1)
    return m


print("Raio   Deslocamento    Acurácia    IoU     Dice    Erro de borda")
for raio in [8, 20, 60, 150]:
    a, b = disco(raio), disco(raio, dx=3)
    acc = ((a > 0) == (b > 0)).mean()
    print(f"{raio:4d}{3:12d} px{acc:12.4f}{iou(a, b):9.3f}{dice(a, b):9.3f}"
          f"{erro_de_borda(a, b):12.2f} px")
# Código 11.3. Avaliação de um detector com precisão, revocação e F1
def iou_caixas(p, q):
    """IoU entre caixas no formato (x1, y1, x2, y2)."""
    larg = max(0, min(p[2], q[2]) - max(p[0], q[0]))
    alt = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = larg * alt
    area = [(c[2] - c[0]) * (c[3] - c[1]) for c in (p, q)]
    return inter / (sum(area) - inter)


def avaliar(deteccoes, reais, limiar_iou=0.5):
    livres, vp = set(range(len(reais))), 0
    for conf, caixa in sorted(deteccoes, reverse=True):
        notas = [(iou_caixas(caixa, reais[j]), j) for j in livres]
        melhor = max(notas, default=(0, None))
        if melhor[0] >= limiar_iou:
            livres.remove(melhor[1])
            vp += 1
    fp, fn = len(deteccoes) - vp, len(livres)
    precisao, revocacao = vp / (vp + fp), vp / (vp + fn)
    f1 = 2 * precisao * revocacao / (precisao + revocacao)
    return vp, fp, fn, precisao, revocacao, f1


reais = [(10, 10, 50, 50), (70, 10, 110, 60), (20, 80, 70, 130),
         (100, 90, 150, 140)]
deteccoes = [(0.95, (12, 11, 52, 49)), (0.90, (72, 14, 112, 62)),
             (0.80, (13, 9, 48, 52)), (0.60, (30, 95, 80, 145)),
             (0.40, (98, 92, 149, 143)), (0.30, (150, 10, 180, 40))]

print("Confiança  IoU mín.   VP  FP  FN   Precisão  Revocação   F1")
for conf_min in [0.2, 0.5, 0.85]:
    for limiar in [0.3, 0.5]:
        d = [x for x in deteccoes if x[0] >= conf_min]
        vp, fp, fn, p, rev, f1 = avaliar(d, reais, limiar)
        print(f"{conf_min:9.2f}{limiar:10.1f}{vp:5d}{fp:4d}{fn:4d}"
              f"{p:11.3f}{rev:11.3f}{f1:8.3f}")
# Código 11.4. Intervalo de confiança por reamostragem
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X / 16.0, y, test_size=0.3,
                                          random_state=0, stratify=y)
acertos = {
    "Regressão logística": LogisticRegression(max_iter=2000)
    .fit(X_tr, y_tr).predict(X_te) == y_te,
    "SVM com núcleo RBF": SVC(C=10).fit(X_tr, y_tr).predict(X_te) == y_te,
}


def intervalo(amostra, repeticoes=5000):
    n = len(amostra)
    idx = np.random.default_rng(0).integers(0, n, (repeticoes, n))
    return np.percentile(amostra[idx].mean(axis=1), [2.5, 97.5])


for nome, a in acertos.items():
    for n in (100, len(a)):
        inf, sup = intervalo(a[:n].astype(float))
        print(f"{nome:20s} n = {n:3d}: acurácia = {a[:n].mean():.3f}, "
              f"IC 95% = [{inf:.3f}, {sup:.3f}]")

dif = acertos["SVM com núcleo RBF"].astype(float) \
    - acertos["Regressão logística"]
inf, sup = intervalo(dif)
print(f"Diferença pareada: {dif.mean():.3f}, IC 95% = [{inf:.3f}, {sup:.3f}]")
# Código 11.5. Vazamento de dados causado por aumento antes da divisão
from sklearn.neighbors import KNeighborsClassifier

g = np.random.default_rng(0)
imagens = g.normal(0, 1, (200, 16 * 16))       # ruído puro, sem padrão
rotulos = g.integers(0, 2, 200)                # rótulos sorteados


def aumentar(X, y, copias=5):
    Xa = np.concatenate([X + g.normal(0, 0.3, X.shape)
                         for _ in range(copias)])
    return Xa, np.tile(y, copias)


def avaliar_knn(X_tr, X_te, y_tr, y_te):
    return KNeighborsClassifier(1).fit(X_tr, y_tr).score(X_te, y_te)


Xa, ya = aumentar(imagens, rotulos)
errado = avaliar_knn(*train_test_split(Xa, ya, test_size=0.3,
                                       random_state=0))
A, B, ya_, yb_ = train_test_split(imagens, rotulos, test_size=0.3,
                                  random_state=0)
certo = avaliar_knn(*[aumentar(A, ya_)[0], B, aumentar(A, ya_)[1], yb_])
print(f"Aumento antes da divisão : acurácia = {errado:.3f}")
print(f"Aumento só no treino     : acurácia = {certo:.3f}")
print("Valor esperado sem padrão: acurácia próxima de 0.500")
# Código 11.6. Registro do ambiente e da entrada de um experimento
import hashlib
import json


def registrar(img, parametros, resultado):
    registro = {
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "entrada_sha256": hashlib.sha256(img.tobytes()).hexdigest()[:16],
        "forma": list(img.shape),
        "tipo": str(img.dtype),
        "parametros": parametros,
        "resultado": resultado,
    }
    with open("experimento.json", "w", encoding="utf-8") as arq:
        json.dump(registro, arq, ensure_ascii=False, indent=2)
    return registro


moedas = data.coins()
limiar, _ = cv2.threshold(moedas, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
registro = registrar(moedas, {"metodo": "otsu", "semente": 0},
                     {"limiar": limiar})
print(json.dumps(registro, ensure_ascii=False, indent=2))
