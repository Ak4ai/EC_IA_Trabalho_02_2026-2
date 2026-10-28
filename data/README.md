# Diretório de Dados

## Dataset: Predict Students' Dropout and Academic Success

- **Fonte:** UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- **Licença:** CC BY 4.0
- **Autores:** Realinho, V., Vieira Martins, M., Machado, J., Baptista, L. (2021)
- **Instâncias:** 4.424 estudantes de ensino superior
- **Atributos:** 36 (todos numéricos; sem valores faltantes)
- **Variável-alvo:** `Target` (três classes: `Dropout`, `Graduate`, `Enrolled`)
- **Desbalanceamento:** Graduate (2209) > Dropout (1421) > Enrolled (794)

## Grupos de Atributos (base do desenho experimental)

| Grupo | Colunas (nomes parciais) | Disponível em |
|---|---|---|
| Matrícula: demografia e histórico | Marital status, Age at enrollment, Gender, Scholarship holder, Debtor, Tuition fees up to date, Application mode/order, Previous qualification, Nationality, Parents' occupation/qualification, etc. | Momento da matrícula |
| 1º Semestre: desempenho acadêmico | Curricular units 1st sem (credited/enrolled/evaluations/approved/grade/without evaluations) | Final do 1º semestre |
| 2º Semestre: desempenho acadêmico | Curricular units 2nd sem (credited/enrolled/evaluations/approved/grade/without evaluations) | Final do 2º semestre |
| Contexto socioeconômico | Unemployment rate, Inflation rate, GDP | Externos (pré-matrícula) |

## Desenho Experimental (Três Cenários)

O estudo compara o desempenho dos 5 modelos em três momentos de predição:

- **Cenário 1 (Matrícula):** apenas atributos disponíveis no ato da matrícula (demografia, histórico acadêmico anterior, fatores socioeconômicos externos).
- **Cenário 2 (Pós 1º Semestre):** Cenário 1 + desempenho do 1º semestre.
- **Cenário 3 (Pós 2º Semestre):** Cenário 2 + desempenho do 2º semestre.

A variável-alvo é binarizada: `Dropout = 1` vs `{Graduate, Enrolled} = 0` (alerta precoce de abandono).

## Reprodução

Para baixar o dataset:
```bash
python -m src.supervised.download_data
```

## Estrutura

- `raw/dataset.csv`: arquivo bruto (ignorado pelo Git)
- `processed/`: partições geradas pelo pipeline (ignoradas pelo Git)
