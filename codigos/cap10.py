# Código 10.1. Linha de base clássica com pixels e com HOG
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X = X.reshape(-1, 8, 8).astype(np.float32) / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)
print("Treino:", X_tr.shape, "Teste:", X_te.shape)


def descritor_hog(imagens):
    ampliadas = [cv2.resize(i, (32, 32), interpolation=cv2.INTER_CUBIC)
                 for i in imagens]
    return np.array([hog(i, orientations=9, pixels_per_cell=(8, 8),
                         cells_per_block=(2, 2)) for i in ampliadas])


for nome, f in [("Pixels", lambda v: v.reshape(len(v), -1)),
                ("HOG", descritor_hog)]:
    svm = SVC(C=10, gamma="scale").fit(f(X_tr), y_tr)
    print(f"{nome:7s}: {f(X_tr).shape[1]:3d} atributos, acurácia = "
          f"{svm.score(f(X_te), y_te):.4f}")
# Código 10.2. Rede convolucional compacta em PyTorch
import torch
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)


class RedeCompacta(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.extrator = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(128, 32), nn.ReLU())
        self.classificador = nn.Linear(32, classes)

    def forward(self, x):
        return self.classificador(self.extrator(x))


def tensor(imagens):
    return torch.from_numpy(np.ascontiguousarray(imagens,
                                                 np.float32)).unsqueeze(1)


def treinar(modelo, X, y, epocas=40, lr=2e-3, lote=64):
    treinaveis = [p for p in modelo.parameters() if p.requires_grad]
    otimizador = torch.optim.Adam(treinaveis, lr=lr)
    X, y = tensor(X), torch.from_numpy(y).long()
    for _ in range(epocas):
        for idx in torch.randperm(len(X)).split(lote):
            otimizador.zero_grad()
            nn.functional.cross_entropy(modelo(X[idx]), y[idx]).backward()
            otimizador.step()
    return modelo.eval()


def acuracia(modelo, X, y):
    with torch.no_grad():
        return (modelo(tensor(X)).argmax(1).numpy() == y).mean()


rede = treinar(RedeCompacta(), X_tr, y_tr)
print("Parâmetros treináveis:", sum(p.numel() for p in rede.parameters()))
print(f"Acurácia no treino: {acuracia(rede, X_tr, y_tr):.4f}")
print(f"Acurácia no teste : {acuracia(rede, X_te, y_te):.4f}")
# Código 10.3. Efeito do pré-processamento na entrada da rede
rng = np.random.default_rng(0)


def sal_pimenta(v, p=0.10):
    v, u = v.copy(), rng.random(v.shape)
    v[u < p / 2], v[u > 1 - p / 2] = 0.0, 1.0
    return v


def por_imagem(f, v):
    return np.array([f(i) for i in v], dtype=np.float32)


def mediana(v):
    return por_imagem(lambda i: cv2.medianBlur(i, 3), v)


def equalizar(v):
    return por_imagem(lambda i: cv2.equalizeHist(
        (i * 255).astype(np.uint8)) / 255.0, v)


ruidosas = sal_pimenta(X_te)
rede_mediana = treinar(RedeCompacta(), mediana(sal_pimenta(X_tr)), y_tr)
rede_ruido = treinar(RedeCompacta(), sal_pimenta(X_tr), y_tr)

testes = [
    ("Treino limpo, teste limpo", rede, X_te),
    ("Treino limpo, teste x 255", rede, X_te * 255),
    ("Treino limpo, teste invertido", rede, 1 - X_te),
    ("Treino limpo, teste equalizado", rede, equalizar(X_te)),
    ("Treino limpo, teste com mediana", rede, mediana(X_te)),
    ("Treino limpo, teste ruidoso", rede, ruidosas),
    ("Treino limpo, ruidoso + mediana", rede, mediana(ruidosas)),
    ("Mediana no treino e no teste", rede_mediana, mediana(ruidosas)),
    ("Ruído no treino, sem filtro", rede_ruido, ruidosas),
]
for nome, modelo, entrada in testes:
    print(f"{nome:33s}: acurácia = {acuracia(modelo, entrada, y_te):.4f}")
# Código 10.4. Embeddings, projeção em duas dimensões e busca por similaridade
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def embedding(modelo, imagens):
    with torch.no_grad():
        e = modelo.extrator(tensor(imagens)).numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def precisao_em_k(consulta, base, y_c, y_b, k=5):
    vizinhos = np.argsort(-consulta @ base.T, axis=1)[:, :k]
    return (y_b[vizinhos] == y_c[:, None]).mean()


e_tr, e_te = embedding(rede, X_tr), embedding(rede, X_te)
p_tr, p_te = [v.reshape(len(v), -1) for v in (X_tr, X_te)]
p_tr = p_tr / np.linalg.norm(p_tr, axis=1, keepdims=True)
p_te = p_te / np.linalg.norm(p_te, axis=1, keepdims=True)
print("Dimensão dos pixels e do embedding:", p_te.shape[1], "e", e_te.shape[1])
print(f"Precisão@5 com pixels   : {precisao_em_k(p_te, p_tr, y_te, y_tr):.4f}")
print(f"Precisão@5 com embedding: {precisao_em_k(e_te, e_tr, y_te, y_tr):.4f}")

fig, eixos = plt.subplots(1, 2, figsize=(9.0, 4.2))
for eixo, v, titulo in zip(eixos, (p_te, e_te),
                           ("(a) Pixels normalizados", "(b) Embeddings")):
    pca = PCA(2).fit(v)
    z = pca.transform(v)
    print(f"{titulo}: variância explicada = "
          f"{pca.explained_variance_ratio_.sum():.3f}")
    for d in range(10):
        eixo.scatter(*z[y_te == d].T, s=8, color=plt.cm.tab10(d), alpha=0.5)
        eixo.text(*np.median(z[y_te == d], axis=0), str(d), fontsize=13,
                  weight="bold", ha="center", va="center",
                  bbox=dict(facecolor="white", edgecolor="none", pad=1))
    eixo.set_title(titulo, fontsize=10)
    eixo.set_xlabel("Componente 1")
    eixo.set_ylabel("Componente 2")
fig.tight_layout()
fig.savefig("fig10_1.png", dpi=200)
# Código 10.5. Aprendizado por transferência em dois cenários
import copy


def experimento(base, classes, Xd, yd, Xt, yt, n, semente):
    """Compara três treinos com n amostras de destino por classe."""
    gerador = np.random.default_rng(semente)
    idx = np.concatenate([gerador.permutation(np.flatnonzero(yd == c))[:n]
                          for c in range(classes)])
    torch.manual_seed(semente)
    do_zero = treinar(RedeCompacta(classes), Xd[idx], yd[idx], epocas=100)

    congelada = copy.deepcopy(base)
    for p in congelada.extrator.parameters():
        p.requires_grad = False
    congelada.classificador = nn.Linear(32, classes)
    treinar(congelada, Xd[idx], yd[idx], epocas=100, lr=2e-2)

    ajustada = copy.deepcopy(base)
    if classes != 10:                        # rótulos novos, camada nova
        ajustada.classificador = nn.Linear(32, classes)
    treinar(ajustada, Xd[idx], yd[idx], epocas=100, lr=1e-3)
    return [acuracia(m, Xt, yt) for m in (do_zero, congelada, ajustada)]


# cenário A: origem com dígitos de 0 a 4, destino com dígitos de 5 a 9
o_tr, d_tr, d_te = y_tr < 5, y_tr >= 5, y_te >= 5
torch.manual_seed(1)
origem = treinar(RedeCompacta(5), X_tr[o_tr], y_tr[o_tr])
cenario_a = (origem, 5, X_tr[d_tr], y_tr[d_tr] - 5, X_te[d_te], y_te[d_te] - 5)

# cenário B: mesmas dez classes, mas com ruído de sal e pimenta de 10%
cenario_b = (rede, 10, sal_pimenta(X_tr), y_tr, ruidosas, y_te)

tamanhos = [1, 2, 5, 10, 20]
fig, eixos = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
for eixo, titulo, cenario in zip(
        eixos, ["Cenário A, classes novas", "Cenário B, imagens ruidosas"],
        [cenario_a, cenario_b]):
    t = np.array([[experimento(*cenario, n, s) for s in range(8)]
                  for n in tamanhos])
    print(titulo)
    print("Por classe   Do zero         Congelada       Ajuste fino")
    for n, linha in zip(tamanhos, t):
        print(f"{n:10d}   " + "   ".join(
            f"{m:.3f} ± {d:.3f}" for m, d in zip(linha.mean(0), linha.std(0))))
    for j, (nome, estilo) in enumerate([("Do zero", "o-"),
                                        ("Extrator congelado", "s--"),
                                        ("Ajuste fino", "^:")]):
        eixo.plot(tamanhos, t[:, :, j].mean(1), estilo, color="black",
                  label=nome)
    eixo.set_title(titulo, fontsize=10)
    eixo.set_xticks(tamanhos)
    eixo.set_xlabel("Amostras de treino por classe")
eixos[0].set_ylabel("Acurácia média no teste")
eixos[1].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("fig10_2.png", dpi=200)
