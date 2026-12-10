# Redução de dimensionalidade × agrupamento de formas de onda sísmicas (v3)

> **v4 (nesta branch):** melhorias da revisão (ruído por semente, métricas balanceadas, SOM em duas etapas, novos
> critérios de k, ruído limitado em banda, diferença crítica), em configurações e pastas próprias. A v3 abaixo continua
> funcionando igual. Veja [`MUDANCAS_v4.md`](MUDANCAS_v4.md) e `notebooks/analise_v4.ipynb`.

Compara **sem redução, PCA, openTSNE e UMAP** combinados com **k-Means, GMM (covariância full e diag) e SOM**, com foco em
**under/overclustering**, em dado sintético (modelo turbidítico de variação de espessura) com ruído de **10, 5 e 2 dB**.
Os rótulos verdadeiros só entram na avaliação.

- **Métricas principais:** ARI e AMI. **Auxiliares (diagnóstico):** homogeneidade e completude.
- **Sem rótulos (escolha de k):** silhouette (todos) e BIC/AIC (GMM). O estudo compara o *k* escolhido com o de melhor ARI.
- **Destino das classes:** para cada execução, quais classes foram **fundidas** (absorvidas por outra) e quais foram **divididas**.
- **Todos os traços** (402 × 322 = 129.444) entram nos experimentos, então os mapas de clusters são completos.
- **Um único notebook:** `notebooks/analise_completa.ipynb`.

## 1. Instalação (Windows / PowerShell)

```powershell
cd C:\caminho\para\seismic_clustering_v3
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
**Não use `pip install -e .`** (se você instalou a versão anterior assim, rode `pip uninstall seismic-cluster`): o notebook
e os scripts já localizam `src/` sozinhos, e uma instalação antiga pode importar o código errado.

## 2. Dados

O modelo é `scripts/modelo_turbidito_variavel.py` (do colega, sem alterações). O gerador chama o modelo com os parâmetros
do tutorial (322 × 402, 4 ms, 25 Hz, horizonte em 1200 ms, PSF σ = 0,08 km, heterogeneidade 0,40, semente 42) e extrai a
janela de 41 amostras centrada no horizonte:

```powershell
python scripts/make_data.py            # cria data/raw/com_psf e data/raw/sem_psf
```
A variante usada é `data.variant` em `config/config.yaml` (**`com_psf`** por padrão: resolução lateral finita, transições
suaves entre classes; `sem_psf` tem transições abruptas e é bem mais fácil). Para o dado que você já tem, basta apontar
`paths.raw_dir` para uma pasta que contenha `com_psf/` (ou `sem_psf/`) com os dois `.npz`.

## 3. Rodar

Rodadas longas pelo terminal (retomáveis; checkpoint por job):
```powershell
python scripts/run_experiments.py                  # todas as condições de ruído do config
python scripts/run_experiments.py --snr 10         # só uma (ex.: para testar o tempo)
python scripts/run_experiments.py --clean          # inclui a condição "sem ruído"
python scripts/run_experiments.py --force          # apaga checkpoints e refaz
```
Depois abra o notebook (`jupyter lab`) e rode de cima para baixo. Com `RUN_EXPERIMENTS = False` ele só lê os resultados.

**Dado sem ruído:** `noise.include_clean: true` no YAML (ou `--clean`, ou `INCLUDE_CLEAN = True` no notebook). Só a condição
que falta é calculada; nada mais muda. **Outros níveis de ruído:** edite `noise.levels_db`.

### Teste rápido (grade reduzida, alguns minutos)
```powershell
python scripts/make_data.py --small
$env:SEISMIC_CONFIG = "config/config_smoke.yaml"
python scripts/run_experiments.py
jupyter lab        # o notebook lê o mesmo SEISMIC_CONFIG
```

## 4. Onde ficam os resultados

```
data/processed/<variante>/<condição>/dataset.npz, meta.json   # volume com ruído (X), rótulos, data_tag
cache/embeddings/                                             # embeddings já calculados (chave inclui o dado)
results/<variante>/<condição>/runs.csv                        # uma linha por (redutor, agrupador, k, semente)
results/<variante>/<condição>/runs_parts/                     # checkpoints + rótulos previstos de cada job (.npz)
results/<variante>/<condição>/manifest.json                   # configuração, versões, hashes dos dados
results/figures/                                              # figuras do notebook (png + pdf)
results/tables/                                               # tabelas do notebook (csv)
```
Colunas principais de `runs.csv`: `ari, ami, homogeneity, completeness`; por classe `dom_cN` (classe que domina o cluster
modal da classe N), `rec_cN` (fração da classe no cluster modal), `spl_cN` (nº efetivo de clusters que a dividem);
`n_recovered`; critérios internos `silhouette_internal, bic, aic`.

## 5. Decisões metodológicas

| Tema | Decisão |
|---|---|
| Normalização | Nenhuma por traço (forma **e** amplitude são o objeto de estudo). |
| Ruído | Gaussiano branco, SNR global = 10·log10(P_sinal/P_ruído), P_sinal = média global de x². Mesma realização (semente 123) para todos os métodos, adicionado antes de qualquer amostragem. |
| Amostragem | Todos os traços (`sampling.n_samples: all`). Um inteiro volta a subamostrar. |
| Sementes | 10; a mesma controla redutor (openTSNE, UMAP) e agrupador. Adicionar sementes reaproveita os checkpoints existentes. |
| Sem vazamento | Redutores e agrupadores nunca recebem rótulos. Rótulos: métricas externas, escolha das configurações de referência (declarada *oracle*) e cores das figuras. |
| k | 3 a 18 (13 valores); k verdadeiro = 9. |
| SOM | Grade retangular o mais quadrada possível (k=9 → 3×3, 12 → 3×4); k primo ou k<4 → 1×k. `n_iterations` fixo (100.000), independente do nº de traços. |
| openTSNE | Substitui o t-SNE do scikit-learn. Resultados dependem de `threads_per_worker`: mantenha-o fixo (1 para reprodutibilidade estrita). |
| Cache | A chave inclui `data_tag` = índices + pré-processamento + ruído + variante + hash dos arquivos brutos; dado novo nunca reaproveita cache/checkpoint antigo. |
| Mapas | Cada cluster é pintado com a cor da **classe dominante**. Painéis mostram a execução de **ARI mediana** entre sementes (a semente é impressa no notebook). |

## 6. Custo computacional

Com todos os traços, os trabalhos mais pesados são o GMM *full* em 41 dimensões (sem redução) e o openTSNE (129 mil pontos).
Os experimentos são retomáveis; rode condição por condição (`--snr 10`) ou reduza `seeds`/`k_values` no YAML se precisar.
Ajuste `compute.n_workers × compute.threads_per_worker` ao número de threads da CPU.
