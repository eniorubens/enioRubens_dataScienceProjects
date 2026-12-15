# KolektorSDD2 · Detecção de defeitos de superfície

[English version](README.en.md)

[Relatório executivo](site/index.html)

O projeto compara cinco modelos que classificam imagens de superfícies industriais como defeituosas ou sem defeito. A CNN de imagem inteira a 160 × 448 px é a referência de uma comparação que inclui um baseline de textura, uma CNN a 96 × 256 px, a MobileNetV3Small com base congelada e uma CNN por faixas. As máscaras fornecem os rótulos e a área anotada para a análise de erros. Os modelos recebem imagens RGB.

## Dados e protocolo

O conjunto tem 3.335 imagens. Das 2.331 imagens do treino oficial, 1.748 foram usadas no ajuste e 583 na validação. O teste oficial, avaliado uma vez com o protocolo congelado, reúne 1.004 imagens, sendo 110 com defeito e 894 sem defeito. A validação definiu um limiar por modelo para maximizar o recall sob o teto experimental de 5% de falsos alarmes. Um escore igual ou superior ao limiar gera alerta. As taxas da tabela foram observadas no teste com os limiares da validação. [Manifesto do protocolo congelado](outputs/congelamento/manifesto_teste_oficial_v1.json)

## Resultados do teste oficial

A precisão média (AP) mede a qualidade do ordenamento por escore. O recall indica a proporção de defeitos detectados. A taxa de falsos alarmes usa como denominador as imagens sem defeito. Os resultados vêm do [relatório oficial gravado](outputs/teste_oficial/avaliacao.json).

| Modelo | AP | Recall | Falsos alarmes | VP / FP / VN / FN | CPU p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Baseline de textura | 0,1587 | 8/110 (7,27%) | 30/894 (3,36%) | 8 / 30 / 864 / 102 | 4,52 / 5,88 |
| CNN inteira 96 × 256 | 0,8142 | 81/110 (73,64%) | 45/894 (5,03%) | 81 / 45 / 849 / 29 | 1,68 / 2,77 |
| CNN inteira 160 × 448 | 0,8241 | 84/110 (76,36%) | 28/894 (3,13%) | 84 / 28 / 866 / 26 | 2,16 / 3,46 |
| MobileNetV3Small | 0,8271 | 86/110 (78,18%) | 52/894 (5,82%) | 86 / 52 / 842 / 24 | 10,24 / 17,72 |
| CNN por faixas | 0,8178 | 82/110 (74,55%) | 29/894 (3,24%) | 82 / 29 / 865 / 28 | 4,11 / 6,72 |

Os escores das redes foram calculados em lotes de 16 imagens. A latência em CPU foi medida com uma imagem por vez, após 20 imagens de aquecimento por modelo, da imagem decodificada ao escore, incluindo o pré-processamento.

A MobileNetV3Small obteve a maior AP e detectou dois defeitos a mais que a referência, com 24 falsos alarmes adicionais. A CNN de 96 × 256 px teve a menor latência mediana. A referência teve a menor taxa de falsos alarmes.

## Recall por área e análise de erros

Os cortes de área vieram dos positivos do ajuste e usam a contagem de pixels anotados na máscara original. A tabela mostra os defeitos detectados sobre o total de defeitos de cada faixa.

| Modelo | Até 1.187 px | 1.188 a 3.671 px | Acima de 3.671 px |
|---|---:|---:|---:|
| Baseline de textura | 1/27 | 4/42 | 3/41 |
| CNN inteira 96 × 256 | 16/27 | 29/42 | 36/41 |
| CNN inteira 160 × 448 | 17/27 | 31/42 | 36/41 |
| MobileNetV3Small | 15/27 | 33/42 | 38/41 |
| CNN por faixas | 18/27 | 29/42 | 35/41 |

A CNN por faixas detectou um defeito a mais que a referência entre os 27 menores e três a menos nas outras duas faixas somadas. Doze defeitos passaram sem alerta nos cinco modelos. A inspeção do notebook 03 mostra as máscaras oficiais e os recortes dos falsos negativos selecionados, além das imagens originais dos falsos alarmes. A comparação é descritiva e a divisão por imagem não estabelece independência por peça física ou lote.

## Etapas dos notebooks

Os três pares de notebooks apresentam a mesma análise em português e inglês e compartilham a lógica em `src/kolektorsdd2/`. O notebook final usa os escores e alertas gravados na avaliação oficial.

| Etapa | PT-BR | EN-US | Evidência |
|---|---|---|---|
| 01 - Dados e protocolo | [PT-BR](notebooks/pt_br/01_dados_e_protocolo.ipynb) | [EN-US](notebooks/en_us/01_dados_e_protocolo.ipynb) | Integridade dos dados, piloto e divisão de desenvolvimento. |
| 02 - Modelos e validação | [PT-BR](notebooks/pt_br/02_modelos_e_validacao.ipynb) | [EN-US](notebooks/en_us/02_modelos_e_validacao.ipynb) | Comparação dos cinco modelos e verificação dos alertas por ID no ensaio do executor. |
| 03 - Teste oficial e análise de erros | [PT-BR](notebooks/pt_br/03_teste_e_analise_de_erros.ipynb) | [EN-US](notebooks/en_us/03_teste_e_analise_de_erros.ipynb) | Métricas do teste, latência, recall por área e análise dos erros selecionados. |

## Execução local

Esta cópia de portfólio inclui as tabelas já executadas. As figuras derivadas de imagens do dataset ficam na versão local. A execução de ponta a ponta requer os dados e os artefatos locais do experimento. O manifesto registra os hashes originais para rastreabilidade.

## Dados e atribuição

As imagens e anotações do Kolektor Surface-Defect Dataset 2 foram fornecidas pelo Kolektor Group d.o.o. e distribuídas pelo ViCoS Lab sob CC BY-NC-SA 4.0. A inspeção visual usa recortes, ampliações e sobreposições derivados das anotações oficiais. [Página do conjunto de dados](https://www2.vicos.si/resources/kolektorsdd2/) · [Licença CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
