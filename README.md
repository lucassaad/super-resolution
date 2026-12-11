# Super-resolution

Projeto de super-resolution baseado na arquitetura SRCNN. Ele usa imagens do conjunto DIV2K para treinar um modelo que amplia imagens em escala 2x.

## Resultados

| Esquerda | Centro | Direita |
|---|---|---|
| Upscaling com bicubic | Upscaling com SRCNN | Imagem original |

![Comparação: bicubic, SRCNN e imagem original, da esquerda para a direita](assests/image.png)

## Etapas

1. **Download:** baixa e organiza o DIV2K em `data/train/hr/` e `data/val/hr/`.
2. **Preparação:** gera `data/processed/train.h5` e `data/processed/val.h5`, com as imagens convertidas para luminância e preparadas para o treino.
3. **Treino:** treina a SRCNN e salva o melhor checkpoint em `results/x2/checkpoints/best.pth`.
4. **Geração:** executa a SRCNN para uma imagem numerada do conjunto de validação.

## Instalação

Na raiz do repositório:

```bash
uv sync
```

## Como executar passo a passo

Execute todos os comandos a partir da raiz do repositório, nesta ordem.

### 1. Instalar as dependências

```bash
uv sync
```

### 2. Baixar o DIV2K

```bash
uv run python src/super_resolution/data/download.py
```

O script organiza as imagens originais em `data/train/hr/` e `data/val/hr/`.

### 3. Preparar os dados de treino e validação

```bash
uv run python src/super_resolution/data/prepare.py
```

Esse passo cria `data/processed/train.h5` e `data/processed/val.h5`.

### 4. Treinar a SRCNN

```bash
uv run python src/super_resolution/training/train.py
```

O melhor checkpoint fica em `results/x2/checkpoints/best.pth`.

### 5. Gerar uma imagem

Passe o número de uma imagem de validação DIV2K com `--image-number`. Por exemplo, para a imagem 801:

```bash
uv run python src/super_resolution/generation/generate.py --image-number 801
```

Os resultados são salvos em `results/x2/generated/`.