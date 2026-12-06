# Avaliação do rastreamento

Aqui está o que usamos para medir se o sistema segue cada nadador sem trocar um pelo outro: o gabarito de um vídeo, as trilhas que cada configuração produziu nesse vídeo e o programa que calcula as métricas. Com esses arquivos dá para refazer a tabela de rastreamento do trabalho sem ter o vídeo, que não está no repositório.

## O gabarito

`gabarito/natacao_teste_4_c1/gt.txt` tem a caixa e a identidade dos oito nadadores do vídeo `natacao_teste_4_c1` em todos os 210 quadros (7 segundos, a 30 quadros por segundo). São 1.680 caixas. O formato é o do MOTChallenge: uma linha por caixa, com o quadro (a partir de 1), a identidade, o x e o y do canto de cima à esquerda, a largura e a altura, em pixels.

Como ele foi feito:

- Partimos de uma marcação automática e revisamos à mão no CVAT. A revisão é por caixas-chave: acertamos a caixa em alguns quadros, e a ferramenta calcula as caixas entre eles.
- O nadador é marcado desde o salto, ainda no ar, com a caixa justa ao corpo.
- Depois da revisão, a altura de seis caixas-chave do deslize submerso passou a ser a mediana das alturas das caixas-chave da mesma raia entre os quadros 40 e 85, e uma caixa-chave que tinha sobrado da marcação automática foi retirada. Isso mudou 109 das 1.680 caixas.
- Das 260 caixas-chave da marcação automática, 228 (88%) continuam iguais no gabarito. O gabarito pode, por isso, favorecer as caixas parecidas com as dela, e não tiramos conclusão das diferenças de localização entre detectores.

É um vídeo só, curto, e ele também foi usado no desenvolvimento do sistema. Não temos gabarito de caixas e identidades para outras provas.

## As trilhas

`trilhas/` tem o que cada configuração produziu no vídeo. Cada linha é uma caixa: o quadro (a partir de 0), a identidade (a coluna `raia`) e os cantos `x1`, `y1`, `x2`, `y2`, em pixels.

| Arquivo | Configuração |
|---|---|
| `detector_atual_sistema_final.csv` | O sistema como está em `sistema_final/`. É o `trilhas.csv` que o `roda_video.py` grava. |
| `detector_atual_sem_raias.csv` | O mesmo ByteTrack do sistema, sem a etapa que deixa um nadador por raia. |
| `detector_atual_valores_padrao.csv` | As mesmas caixas do detector, com o corte de confiança padrão do Ultralytics (0,25) e o ByteTrack com os valores padrão da biblioteca, sem a supressão de caixas contidas e sem a etapa de raias. |
| `detector_anterior_sistema_final.csv`, `detector_anterior_sem_raias.csv`, `detector_anterior_valores_padrao.csv` | As mesmas três configurações com o detector anterior, treinado só com o conjunto público. |
| `primeira_versao_como_estava.csv` | A primeira versão do projeto (commit `f57efbc`), com o YOLO11x e os limiares daquela versão. |
| `primeira_versao_limiares_ajustados.csv` | A primeira versão com os três limiares de rastreamento ajustados. |

Nos dois arquivos da primeira versão, o número do quadro, que começava em 1, foi renumerado a partir de 0, e ficaram só as colunas usadas na conta.

## Os programas

- `metricas_rastreamento.py` calcula HOTA, IDF1 e MOTA. O HOTA é a média de 19 limiares de localização, de 0,05 a 0,95; o MOTA e o IDF1 usam IoU de 0,5.
- `mede_rastreamento.py` lê o gabarito e as trilhas e imprime a tabela.
- `confere_metricas.py` confere o programa das métricas com seis casos calculados à mão, com uma segunda implementação do HOTA e com a biblioteca `motmetrics`, se ela estiver instalada.
- `faz_trilhas_de_comparacao.py` gera as trilhas sem a etapa de raias e com os valores padrão, a partir do `deteccoes.csv` que o `roda_video.py` grava na pasta de saída do vídeo.

Para refazer a tabela, bastam `numpy` e `scipy`, que já estão no `requirements.txt` do sistema:

```
cd avaliacao_rastreamento
python mede_rastreamento.py
```

O resultado tem de ser este:

```
gabarito: 1680 caixas, 8 nadadores, 210 quadros
configuração                                HOTA  IDF1  MOTA trocas perdidas falsas identidades
detector atual, sistema final               72.0  96.5  93.2      0       94     20           8
detector atual, sem a etapa de raias        70.9  95.1  91.1      1      107     41          12
detector atual, valores padrão              71.1  95.1  91.2      1      106     40          13
detector anterior, sistema final            72.8  97.9  95.8      0       69      1           8
detector anterior, sem a etapa de raias     72.6  97.7  95.6      0       73      1           8
detector anterior, valores padrão           71.3  96.2  94.5      4       87      1          12
primeira versão, três limiares ajustados    71.0  92.2  87.5      4      198      8           8
primeira versão, como estava                51.5  75.6  61.0      8      643      4           8
```

`trocas` são as trocas de identidade. Uma caixa do gabarito conta como perdida quando nenhuma caixa do sistema a cobre com IoU de pelo menos 0,5, e uma caixa do sistema nessa situação conta como falsa. `identidades` é quantas identidades a configuração criou para os oito nadadores.

Para conferir o programa das métricas:

```
python confere_metricas.py
```

A última linha tem de ser `FALHAS: nenhuma`.

Quem tiver o vídeo pode gerar de novo as trilhas de comparação. Primeiro roda o sistema, que grava as detecções; depois:

```
python faz_trilhas_de_comparacao.py ../sistema_final/saidas/natacao_teste_4_c1/deteccoes.csv 210 30 trilhas_refeitas
```

Os dois arquivos que saem em `trilhas_refeitas/` têm de ser iguais a `trilhas/detector_atual_sem_raias.csv` e a `trilhas/detector_atual_valores_padrao.csv`.
