# v4: melhorias da revisão (branch `claude/dreamy-newton-1r4nca`)

Nada da v3 foi removido. `config/config.yaml` e `notebooks/analise_completa.ipynb` continuam reproduzindo a v3: os mesmos
`job_id`, a mesma chave de cache, o mesmo `data_tag` e os mesmos números. Isso foi conferido no dado reduzido: os
checkpoints antigos são reconhecidos e jobs recalculados dão métricas idênticas. As melhorias só entram com os
arquivos de configuração novos, que gravam em pastas próprias.

| Arquivo | Para quê | Resultados em |
|---|---|---|
| `config/config_v4.yaml` | todas as melhorias, ruído branco (comparável à v3) | `results_v4/`, `data/processed_v4/` |
| `config/config_v4_banda.yaml` | v4 + ruído limitado em banda e com correlação lateral | `results_v4_banda/` |
| `config/config_v4_smoke.yaml`, `config_v4_banda_smoke.yaml` | testes rápidos (grade 101 × 121) | `results_smoke_v4*/` |
| `notebooks/analise_v4.ipynb` (+ `.py` pareado pelo jupytext) | análise da v4 e comparação com a v3 | `results_v4/figures`, `results_v4/tables` |

## Como rodar

```powershell
python scripts/run_experiments.py --config config/config_v4.yaml            # todas as condições
python scripts/run_experiments.py --config config/config_v4.yaml --snr 10   # uma condição por vez
python scripts/run_experiments.py --config config/config_v4_banda.yaml      # opcional: ruído realista
jupyter lab   # abra notebooks/analise_v4.ipynb (padrão: config_v4.yaml; outro arquivo via SEISMIC_CONFIG)
```

Teste rápido: `python scripts/make_data.py --small` e depois `--config config/config_v4_smoke.yaml`.
Testes do código: `pip install -r requirements-dev.txt` e `python -m pytest tests`.

## O que mudou e por quê

**1a. Uma realização de ruído por semente** (`noise.vary_with_seed: true`). Na v3 o ruído era sempre o mesmo
(semente 123). Por isso, em "Sem redução" e PCA, as 10 sementes só variavam a inicialização do agrupador, e os testes
estatísticos mediam estabilidade, não diferença entre métodos. Agora a semente *s* usa o ruído `123 + s`. A semente 0
continua com o mesmo ruído da v3. O dado limpo fica em `dataset.npz` e cada job gera a sua realização
(`pipeline.job_matrix`). As chaves de cache incluem a realização.

**1b. Métricas balanceadas** (`metrics.py`), calculadas em toda execução, sem custo relevante:
- `f1_macro`: média simples, entre as 9 classes, do melhor F1 de cada classe contra qualquer cluster. Cai tanto na
  fusão quanto na divisão e vale para qualquer k. Perder uma classe pequena custa 1/9.
- `ari_struct`, `ami_struct`: ARI e AMI só nos traços das estruturas (`data.background_class: 1`, o Folhelho, fica de
  fora).
- `f1_c1` … `f1_c9`: F1 por classe (heatmap na seção 3.3 do notebook).

No teste reduzido, o openTSNE e o UMAP tinham ARI de 0,2 a 0,4 contra 0,9 do PCA. Boa parte dessa diferença vem de
dividirem o Folhelho, que domina o ARI. As métricas novas separam isso de perder estruturas de fato.

**1c. SOM em duas etapas** (`clusterers.som_proto`). Treina um SOM 10×10 uma vez por embedding e semente, depois roda
k-Means sobre os protótipos, ponderado pelo nº de traços de cada um. Cada traço recebe o cluster do seu protótipo.
Na v3 a grade mudava com k (7 → 1×7, 8 → 2×4, 9 → 3×3, 11 → 1×11), o que criava saltos nas curvas. Também é muito mais
barato: 1 treino de SOM por job em vez de 13. O SOM antigo continua disponível (`clusterers.som.enabled: true`).

**1d. Critérios internos.** Calinski-Harabasz (maior) e Davies-Bouldin (menor) entram em todas as execuções. A
silhouette usa 10 mil pontos (`evaluation.silhouette_sample`; na v3 eram 2.000). `k_selection` aceita esses critérios e
mede a perda em qualquer métrica (`metric="f1_macro"`).

**1e. Ruído realista** (`config_v4_banda.yaml`). `noise.type: bandlimited` com filtro trapezoidal `band_hz: [3, 8, 50, 70]`
e `noise.spatial_sigma: 1.0` (correlação lateral em traços). O ruído é renormalizado para que o SNR medido seja exato.

**1f. openTSNE com 1000 iterações** (eram 500). A divergência KL final aparece numa tabela do notebook para conferir a
convergência.

**2. Estatística** (`analysis.py`):
- **Diferença crítica**: diagrama de Friedman + Nemenyi (`critical_difference`, `plot_critical_difference`). Compara
  todos os pares sem escolher um vencedor com os mesmos dados.
- **Friedman**: ganhou `p_holm`, corrigido sobre todas as condições e valores de k.
- **Wilcoxon**: ganhou o IC 95% bootstrap da diferença média. No notebook v4, a referência é fixa
  (`Sem redução + k-Means`), não o melhor método.

**3. Figuras:**
- MTD em vinho (`#882255`). O cinza-escuro antigo, quando dividido, gerava um tom igual ao do Folhelho.
- Rótulo "over →" posicionado corretamente.
- Curvas vs. k com todas as configurações em linhas finas (`show_all=True`).
- Heatmap de F1 por classe e diagrama de diferença crítica.
- Curvas de critérios com CH e DB.

**4. Reprodutibilidade:**
- `requirements-lock.txt` com as versões exatas testadas (Python 3.13, Linux). Em outra versão do Python, algumas
  versões fixadas podem não existir; nesse caso use `requirements.txt`. O `manifest.json` de cada condição continua
  registrando as versões usadas.
- `tests/` com 31 testes.
- `requirements-dev.txt` (pytest, jupytext).
- O notebook v4 é pareado com o `.py` pelo jupytext: `jupytext --sync notebooks/analise_v4.ipynb`.

## Custo esperado (dado completo)

- **openTSNE**: o dobro das iterações. Continua sendo o job mais caro.
- **SOM**: 13 treinos por job viram 1.
- **Silhouette**: com 10 mil pontos, cerca de 25× mais cara por chamada que com 2.000, ainda pequena perto do GMM full
  em 41 dimensões.
- **PCA**: com ruído por semente, é calculado uma vez por semente (antes, uma vez por condição). É barato.

Se o tempo apertar, os primeiros ajustes são `evaluation.silhouette_sample: 5000` e
`reducers.opentsne.fixed.n_iter: 750`.
