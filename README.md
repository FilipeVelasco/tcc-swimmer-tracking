# Contando braçadas em vídeos de natação

Quantas braçadas cada nadador deu naquele trecho da prova? Técnicos contam isso à mão, olhando o vídeo, nadador por nadador. Este projeto tenta fazer a conta sozinho: recebe o vídeo de uma prova, encontra os nadadores, acompanha cada um na sua raia e conta as braçadas.

Ele é o nosso Trabalho de Conclusão de Curso em Ciência da Computação na Universidade Federal de Ciência e Inovação do Rio de Janeiro (UFCI/RJ), feito por João Bello Accioly e Filipe Serra Velasco. O texto completo do trabalho está em [texto/TCC_Accioly_Velasco_2026.pdf](texto/TCC_Accioly_Velasco_2026.pdf).

## Como funciona

O sistema faz três coisas, uma depois da outra:

1. **Acha os nadadores.** Um detector YOLO11m, que treinamos com um conjunto público de imagens e com quadros de transmissões de outros 22 grupos de competição, marcados por nós, marca uma caixa em volta de cada nadador em cada quadro.
2. **Acompanha cada um na sua raia.** O ByteTrack liga as caixas de um quadro ao outro, e uma regra simples garante um nadador por raia.
3. **Conta as braçadas.** Uma rede pequena olha o movimento dentro da caixa de cada nadador e marca o instante de cada braçada. Quando o ritmo que ela encontra sai irregular, vale a contagem pelo respingo na água.

No crawl cada braço conta uma braçada. Na borboleta, cada ciclo.

## Como rodar

```
cd sistema_final
pip install -r requirements.txt   # antes, instale o torch indicado para a sua máquina (pytorch.org)
python roda_video.py prova.mp4 --nado crawl
```

O sistema estima quantos nadadores aparecem (dá para informar com `--nadadores 8`) e, se o vídeo tiver troca de câmera, conta cada tomada separada. O resultado sai em `sistema_final/saidas/`: uma tabela com a contagem de cada raia, o instante de cada braçada e o vídeo com as caixas e a contagem desenhadas. Os detalhes estão no [LEIA-ME do sistema](sistema_final/LEIA-ME.md).

## Como foi o resultado

| O que medimos | Resultado |
|---|---|
| Achar os nadadores (mAP@0,5, cada competição avaliada por um modelo que não a viu) | 0,730 (0,700 sem os quadros novos) |
| Seguir os nadadores sem trocar um pelo outro (IDF1, num vídeo de 8 nadadores) | 96,5 (97,9 com o detector anterior) |
| Contar as braçadas, nos vídeos usados no desenvolvimento | erro médio de 1,10 braçada por nadador¹ |
| Contar as braçadas em provas que o sistema nunca tinha visto: Paris 2024, 32 nadadores, com o detector anterior | erro médio de 0,98 braçada por nadador² |
| Contar as braçadas em provas que o sistema nunca tinha visto: Santiago 2023, 32 nadadores | erro médio de 2,08 braçadas por nadador² |
| Para comparar: duas pessoas contando os mesmos nadadores | diferença média de 0,45 braçada |

¹ Com o detector anterior, nas mesmas condições, era de 1,26. Para comparar os dois, cada trilha do detector atual recebe a raia da trilha do detector anterior com que mais coincide, se coincidir em pelo menos 20% dos quadros. Esse limite foi baixado de 50% depois de vermos o resultado, porque com 50% uma trilha certa e mais longa ficava sem raia; com 50%, o erro é de 1,21.

² Nos dois testes, as braçadas foram marcadas antes, e o sistema rodou uma única vez, sem nenhum ajuste depois. Em Paris, ao rever as marcas, retiramos 4 braçadas que o fim do vídeo cortou pela metade, e o erro passou a 0,86. Em Santiago, o detector anterior errou 2,58 e perdeu 2 dos 32 nadadores.

O sistema erra mais quando o desenho da transmissão (bandeiras, velocidades, nomes) cobre a raia, e na braçada que fica cortada no fim do vídeo. Em Santiago, a rede achou ritmo irregular em 22 das 32 raias, e nelas valeu a contagem pelo respingo, que erra mais no crawl: onde valeu a rede, o erro foi de 0,60 braçada; onde valeu o respingo, de 2,75.

## O que tem aqui

| Pasta | O que é |
|---|---|
| [`sistema_final/`](sistema_final/LEIA-ME.md) | O sistema, com os pesos do detector e da rede de contagem. |
| [`treinamento/`](treinamento/LEIA-ME.md) | O código que treinou o detector e a rede de contagem. |
| [`marcacoes_braçadas/`](marcacoes_braçadas/LEIA-ME.md) | As braçadas que marcamos à mão, vendo os vídeos. São o gabarito das contagens. |
| [`avaliacao_rastreamento/`](avaliacao_rastreamento/LEIA-ME.md) | O gabarito de caixas e identidades de um vídeo, as trilhas de cada configuração e o programa que calcula as métricas de rastreamento. |

Os vídeos não estão aqui, porque são de transmissões e de bancos de imagens. O LEIA-ME das marcações diz o que é cada arquivo.

A primeira versão do projeto, que tentava contar as braçadas pela estimativa de pose, foi substituída por este sistema. Ela continua no histórico do repositório, no commit `f57efbc`.

## Dados de outros autores

- O detector foi treinado com o conjunto *Swimmer-detection*, versão 1, do Roboflow Universe, sob licença CC BY 4.0: <https://universe.roboflow.com/swimmingdetection/swimmer-detection-gjwyk/dataset/1>.
- O detector também foi treinado com quadros de transmissões de natação publicadas no YouTube, marcados por nós. As imagens não estão aqui; a lista dos vídeos, com o canal de cada um, está em [`treinamento/detector/fontes_dados_novos.csv`](treinamento/detector/fontes_dados_novos.csv).
- A rede de contagem foi pré-treinada com a base pública de T. Woinoski e I. V. Bajić, do artigo *Swimmer Stroke Rate Estimation From Overhead Race Video* (2021): <https://arxiv.org/abs/2104.12056>.

## Limites

- Só crawl e borboleta.
- Quem roda informa o nado. O número de nadadores é estimado e deve ser conferido: ele erra quando um nadador fica escondido na maior parte do vídeo.
- Com troca de câmera, cada tomada é contada à parte. O sistema não reconhece o mesmo nadador de uma tomada para outra.
