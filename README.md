# Visão computacional com Python

**Do processamento de imagens às redes neurais**

Códigos do livro publicado pela Editora Poisson.

| Dado | Informação |
|---|---|
| Autoria | Andressa Gomes Moreira |
| Editora | Editora Poisson |
| Ano | 2027 |
| ISBN |  |
| DOI |  |

## Sobre os códigos

Este repositório reúne os 69 códigos apresentados nos 12 capítulos do livro. Cada arquivo `capXX.py` traz os códigos de um capítulo, na mesma ordem e com a mesma numeração usada no texto. O arquivo `visao.py` corresponde ao Código 1.1 e contém as funções de apoio usadas pelos demais.

As imagens de teste vêm com a biblioteca scikit-image ou são geradas pelos próprios códigos. Não é preciso baixar bases de dados.

## Conteúdo

| Arquivo | Códigos | Assunto |
|---|---|---|
| `visao.py` | 1.1 | Funções de apoio para carregar e exibir imagens e calcular PSNR e IoU |
| `cap01.py` | 1.2 a 1.8 | Fundamentos de imagens e ambiente Python |
| `cap02.py` | 2.1 a 2.5 | Transformações de intensidade e histogramas |
| `cap03.py` | 3.1 a 3.6 | Filtragem espacial, suavização e realce |
| `cap04.py` | 4.1 a 4.6 | Domínio da frequência e filtragem espectral |
| `cap05.py` | 5.1 a 5.6 | Restauração e degradação de imagens |
| `cap06.py` | 6.1 a 6.5 | Espaços de cor e processamento cromático |
| `cap07.py` | 7.1 a 7.6 | Morfologia matemática |
| `cap08.py` | 8.1 a 8.6 | Segmentação clássica, limiarização, regiões e contornos |
| `cap09.py` | 9.1 a 9.5 | Bordas, cantos e características locais |
| `cap10.py` | 10.1 a 10.5 | Redes convolucionais, embeddings e transferência |
| `cap11.py` | 11.1 a 11.6 | Avaliação de resultados e reprodutibilidade |
| `cap12.py` | 12.1 a 12.5 | Projeto integrador de contagem e medição de moedas |

## Instalação

Recomenda-se usar um ambiente virtual.

```bash
python -m venv visao
source visao/bin/activate        # no Windows: visao\Scripts\activate
pip install numpy opencv-python scikit-image scipy
pip install scikit-learn matplotlib torch
```

O PyTorch (`torch`) é usado apenas no Capítulo 10.

As saídas impressas no livro foram obtidas com as versões abaixo.

| Biblioteca | Versão |
|---|---|
| Python | 3.13 |
| numpy | 2.5.3 |
| opencv-python | 5.0.0 |
| scikit-image | 0.26.0 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| torch | 2.16.0 |

Essas versões do NumPy e do SciPy exigem Python 3.12 ou superior.

## Como executar

Mantenha todos os arquivos na mesma pasta e execute o capítulo desejado.

```bash
python cap01.py
```

As figuras são abertas em janelas, e o programa só continua depois que cada janela é fechada. Para executar tudo sem abrir janelas, use o comando abaixo no Linux ou no macOS. As figuras continuam sendo gravadas em disco.

```bash
MPLBACKEND=Agg python cap01.py
```

No PowerShell do Windows, o equivalente é:

```powershell
$env:MPLBACKEND="Agg"; python cap01.py
```

Os códigos de um mesmo capítulo compartilham variáveis e funções. Em um caderno Jupyter, execute os trechos na ordem em que aparecem.

## Arquivos gerados

Cada capítulo grava suas figuras na pasta de execução, com nomes como `fig3_1.png`, que corresponde à Figura 3.1 do livro. Alguns capítulos gravam também outros arquivos.

| Capítulo | Arquivos |
|---|---|
| 1 | `xicara.png` e `xicara.jpg` |
| 6 | `coffee.png` |
| 11 | `experimento.json` |
| 12 | `moedas.csv` |

## Reprodução dos resultados

- Os sorteios usam sementes fixas, e as saídas devem coincidir com as do livro nas versões indicadas.
- Os capítulos 1 a 9, 11 e 12 também foram executados com OpenCV 4.14 e NumPy 2.2. Houve pequenas diferenças numéricas apenas nos códigos 2.5, 8.2 e 9.5, além das versões registradas pelo Código 11.6.
- O Capítulo 10 treina várias redes e levou cerca de 4 minutos em um processador comum, sem GPU. Seus resultados podem variar conforme a versão do PyTorch e o processador.

## Imagens de terceiros

As imagens abaixo são distribuídas com a scikit-image. A autoria e a licença seguem a [documentação da biblioteca](https://scikit-image.org/docs/stable/api/skimage.data.html).

| Imagem | Autoria ou acervo | Licença informada |
|---|---|---|
| coffee | Rachel Michetti, cortesia de Pikolo Espresso Bar | CC0 |
| chelsea | Stéfan van der Walt | CC0 |
| horse | Andreas Preuss | CC0 |
| coins | Brooklyn Museum | Sem restrições de direitos conhecidas |

O Capítulo 10 usa a base de dígitos manuscritos distribuída com a scikit-learn.

## Como citar

> MOREIRA, Andressa Gomes. **Visão computacional com Python**: do processamento de imagens às redes neurais. [LOCAL]: Editora Poisson, 2027. ISBN [ISBN]. DOI: [DOI].

```bibtex
@book{visao_computacional_python,
  author    = {MOREIRA, Andressa Gomes},
  title     = {Visão computacional com Python: do processamento de imagens às redes neurais},
  publisher = {Editora Poisson},
  address   = {[LOCAL]},
  year      = {2027},
  isbn      = {[ISBN]},
  doi       = {[DOI]}
}
```

## Contato

andressagomesm26@gmail.com

