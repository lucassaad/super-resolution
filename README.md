# Super-resolution

Projeto de super-resolution baseado na arquitetura SRCNN. Ele usa imagens do conjunto DIV2K para treinar um modelo que amplia imagens em escala 2x.

## Etapas

1. **Download do Kaggle:** baixa o dataset DIV2K.
2. **Downsampling:** cria imagens de baixa resolução a partir das imagens originais.
3. **Preparação:** converte as imagens para escala de cinza e gera os arquivos `train.h5` e `val.h5`.
4. **Treino:** usa os arquivos HDF5 para treinar a SRCNN e salvar os pesos em `outputs/x2/`.

## Instalação

Na raiz do repositório:

```bash
uv sync
```

## Como executar

Execute os comandos nesta ordem:

```bash
uv run python src/super_resolution/dataset/kaggle.py
uv run python src/super_resolution/downsample/downsampling.py
uv run python src/super_resolution/prepare.py
uv run python src/super_resolution/train.py
```

As imagens devem estar organizadas em:

```text
src/super_resolution/dataset/train/hr/
src/super_resolution/dataset/train/lr/
src/super_resolution/dataset/val/hr/
src/super_resolution/dataset/val/lr/
```

O treino gera os pesos de cada época e o melhor modelo em `outputs/x2/best.pth`.