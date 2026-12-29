# Código 5.1. Geração dos modelos de ruído e verificação das estatísticas
import cv2
import numpy as np
import matplotlib.pyplot as plt
from visao import carregar_xicara, mostrar, psnr

rng = np.random.default_rng(42)


def para_uint8(img):
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def ruido_gaussiano(img, sigma):
    return para_uint8(img + rng.normal(0, sigma, img.shape))


def ruido_sal_pimenta(img, p):
    saida, u = img.copy(), rng.random(img.shape)
    saida[u < p / 2] = 0
    saida[u > 1 - p / 2] = 255
    return saida


def ruido_speckle(img, sigma):
    return para_uint8(img * (1 + rng.normal(0, sigma, img.shape)))


# imagem de teste com dois patamares, 60 à esquerda e 160 à direita
teste = np.full((200, 200), 60, np.uint8)
teste[:, 100:] = 160
ruidosas = {"Gaussiano": ruido_gaussiano(teste, 12),
            "Sal e pimenta": ruido_sal_pimenta(teste, 0.10),
            "Speckle": ruido_speckle(teste, 0.12)}

for nome, img in ruidosas.items():
    e, d = img[:, :100], img[:, 100:]
    print(f"{nome:14s}: patamar 60 -> {e.mean():6.2f} ± {e.std():5.2f}   "
          f"patamar 160 -> {d.mean():6.2f} ± {d.std():5.2f}")

fig, eixos = plt.subplots(2, 3, figsize=(9.0, 5.2))
for j, (nome, img) in enumerate(ruidosas.items()):
    eixos[0, j].imshow(img, cmap="gray", vmin=0, vmax=255)
    eixos[0, j].set_title(f"({'abc'[j]}) {nome}", fontsize=10)
    eixos[0, j].axis("off")
    eixos[1, j].hist(img.ravel(), bins=128, range=(0, 256), color="black")
    eixos[1, j].set_xlabel("Nível de cinza")
eixos[1, 0].set_ylabel("Número de pixels")
fig.tight_layout()
fig.savefig("fig5_1.png", dpi=200)
# Código 5.2. Estimação do desvio padrão do ruído gaussiano
imagem = carregar_xicara()


def sigma_regiao(img, regiao):
    """Desvio padrão em uma região lisa escolhida pelo usuário."""
    return img[regiao].astype(np.float64).std()


def sigma_robusto(img):
    """Mediana dos desvios absolutos de uma diferença diagonal."""
    f = img.astype(np.float64)
    d = (f[1:, 1:] - f[1:, :-1] - f[:-1, 1:] + f[:-1, :-1]) / 2
    return np.median(np.abs(d - np.median(d))) / 0.6745


pires = (slice(124, 164), slice(39, 79))
print("Sigma real   Região lisa     Estimador robusto")
for sigma in [0, 5, 10, 20, 40]:
    g = ruido_gaussiano(imagem, sigma)
    print(f"{sigma:10d}{sigma_regiao(g, pires):16.2f}{sigma_robusto(g):20.2f}")
# Código 5.3. Filtro adaptativo local de redução de ruído
def adaptativo(img, variancia_ruido, lado=7):
    g = img.astype(np.float64)
    media = cv2.blur(g, (lado, lado))
    variancia = cv2.blur(g ** 2, (lado, lado)) - media ** 2
    razao = variancia_ruido / np.maximum(variancia, 1e-6)
    return para_uint8(g - np.minimum(razao, 1.0) * (g - media))


ruidosa = ruido_gaussiano(imagem, 20)
sigma_est = sigma_robusto(ruidosa)
media7 = cv2.blur(ruidosa, (7, 7))
adapt7 = adaptativo(ruidosa, sigma_est ** 2)

print(f"Desvio padrão estimado: {sigma_est:.2f}")
for nome, img in [("Ruidosa", ruidosa), ("Média 7 x 7", media7),
                  ("Adaptativo 7 x 7", adapt7)]:
    print(f"{nome:17s}: PSNR = {psnr(imagem, img):5.2f} dB")

r = (slice(120, 320), slice(120, 320))
mostrar([ruidosa[r], media7[r], adapt7[r]],
        ["(a) Ruído gaussiano", "(b) Média 7 x 7",
         "(c) Adaptativo 7 x 7"], "fig5_2.png")
# Código 5.4. Filtro de mediana adaptativo para ruído impulsivo intenso
def mediana_adaptativa(img, lado_max=9):
    """Aumenta a janela até que a mediana deixe de ser um impulso."""
    saida = img.copy()
    pendente = np.ones(img.shape, dtype=bool)
    for lado in range(3, lado_max + 1, 2):
        elem = np.ones((lado, lado), np.uint8)
        zmin, zmax = cv2.erode(img, elem), cv2.dilate(img, elem)
        zmed = cv2.medianBlur(img, lado)
        valida = pendente & (zmed > zmin) & (zmed < zmax)
        impulso = (img <= zmin) | (img >= zmax)
        saida[valida & impulso] = zmed[valida & impulso]
        pendente &= ~valida
    saida[pendente] = zmed[pendente]
    return saida


print("Densidade   Ruidosa   Mediana 3   Mediana 7   Adaptativa")
for p in [0.05, 0.20, 0.40, 0.60]:
    g = ruido_sal_pimenta(imagem, p)
    m3, m7, ma = cv2.medianBlur(g, 3), cv2.medianBlur(g, 7), \
        mediana_adaptativa(g)
    print(f"{p:8.0%}{psnr(imagem, g):11.2f}{psnr(imagem, m3):12.2f}"
          f"{psnr(imagem, m7):12.2f}{psnr(imagem, ma):13.2f}")
    if p == 0.40:
        mostrar([g[r], m7[r], ma[r]],
                ["(a) Sal e pimenta, 40%", "(b) Mediana 7 x 7",
                 "(c) Mediana adaptativa"], "fig5_3.png")
# Código 5.5. Degradação por movimento e deconvolução inversa e de Wiener
def psf_movimento(forma, comprimento):
    """Borrão horizontal com centro na origem, soma unitária."""
    h = np.zeros(forma)
    for k in range(comprimento):
        h[0, (k - comprimento // 2) % forma[1]] = 1.0 / comprimento
    return h


def degradar(img, h, sigma):
    H = np.fft.fft2(h)
    g = np.fft.ifft2(np.fft.fft2(img.astype(np.float64)) * H).real
    return g + rng.normal(0, sigma, img.shape)


def wiener(g, h, K):
    H, G = np.fft.fft2(h), np.fft.fft2(g)
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    return np.clip(np.fft.ifft2(W * G).real, 0, 255)


h = psf_movimento(imagem.shape, 13)
g = degradar(imagem, h, 2.0)
print("Menor valor de |H(u,v)|:", f"{np.abs(np.fft.fft2(h)).min():.1e}")
print(f"Degradada      : PSNR = {psnr(imagem, g):5.2f} dB")
for K in [0, 1e-4, 1e-3, 1e-2, 1e-1]:
    nome = "Inverso" if K == 0 else f"Wiener {K:g}"
    print(f"{nome:15s}: PSNR = {psnr(imagem, wiener(g, h, K)):5.2f} dB")

mostrar([para_uint8(g), para_uint8(wiener(g, h, 0)),
         para_uint8(wiener(g, h, 1e-2))],
        ["(a) Borrão e ruído", "(b) Filtro inverso",
         "(c) Wiener, K = 0,01"], "fig5_4.png")
# Código 5.6. Sensibilidade ao erro na estimativa da degradação
comprimentos = np.arange(7, 20, 2)
valores = [psnr(imagem, wiener(g, psf_movimento(imagem.shape, c), 1e-2))
           for c in comprimentos]
for c, valor in zip(comprimentos, valores):
    print(f"Comprimento suposto = {c:2d}: PSNR = {valor:5.2f} dB")

fig, eixo = plt.subplots(figsize=(5.6, 3.4))
eixo.plot(comprimentos, valores, "o-", color="black")
eixo.axhline(psnr(imagem, g), linestyle="--", color="gray")
eixo.text(6.9, psnr(imagem, g) + 0.12, "sem restauração", color="gray")
eixo.set_xlabel("Comprimento suposto do borrão (pixels)")
eixo.set_ylabel("PSNR (dB)")
fig.tight_layout()
fig.savefig("fig5_5.png", dpi=200)
