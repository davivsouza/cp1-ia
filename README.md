# Checkpoint 01 - Treinamento e Deploy de Modelos de Machine Learning

# Davi Vasconcelos Souza Rm 559906
# Gustavo Dantas Oliveira Rm 560685
# Arthur Henrique Marino de Oliveira Borges Rm 560820
# Gustavo Alves Ramos Rm 561055

## Estrutura do repositório

- `questao_01.csv`: dataset usado no treinamento.
- `train_model.py`: script que treina `KNN` e `Decision Tree`, compara os resultados e salva o melhor modelo.
- `train_diabetes_model.py`: script que treina o modelo da segunda parte com `Random Forest`.
- `artifacts/model.pkl`: arquivo do melhor modelo treinado, usado pela API.
- `artifacts/model_info.json`: metadados com acurácia e comparação dos algoritmos.
- `artifacts/diabetes_model.pkl`: arquivo do modelo treinado para o dataset de diabetes.
- `artifacts/diabetes_model_info.json`: metadados do modelo de diabetes.
- `app.py`: API HTTP para predição.
- `cp1.ipynb`: notebook com o passo a passo de exploração, comparação de algoritmos e treinamento.
- `requirements.txt`: dependências do projeto.
- `Dockerfile`: empacotamento para deploy em container.

## Modelos comparados

O exercício compara dois algoritmos de classificação supervisionada:

- `KNN`
- `Decision Tree`

O script [train_model.py](c:/Users/Pichau/Documents/cp1-ia/train_model.py) faz:

1. leitura do dataset;
2. separação em treino e teste;
3. treinamento dos dois modelos;
4. cálculo da acurácia;
5. escolha automática do melhor modelo;
6. salvamento do melhor modelo em `artifacts/model.pkl`.

## Como executar localmente

1. Crie e ative um ambiente virtual:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Treine os dois algoritmos e gere o melhor modelo:

```bash
python train_model.py
```

Esse comando gera:

- `artifacts/model.pkl`
- `artifacts/model_info.json`

4. Gere o modelo da segunda parte:

```bash
python train_diabetes_model.py
```

Esse comando gera:

- `artifacts/diabetes_model.pkl`
- `artifacts/diabetes_model_info.json`

5. Suba a API:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

6. Acesse a documentação interativa:

```text
http://localhost:8000/docs
```

## Exemplo de teste da API

### `POST /predict`

Payload:

```json
{
  "V1": 63.027818,
  "V2": 22.552586,
  "V3": 39.609117,
  "V4": 40.475232,
  "V5": 98.672917,
  "V6": -0.2544
}
```

Exemplo com `curl`:

```bash
curl -X POST "http://localhost:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"V1\":63.027818,\"V2\":22.552586,\"V3\":39.609117,\"V4\":40.475232,\"V5\":98.672917,\"V6\":-0.2544}"
```



### 1. Criar a imagem localmente

```bash
docker build -t spine-diagnostic-api .
```

### 2. Testar a imagem

```bash
docker run -p 8000:8000 spine-diagnostic-api
```

## Observações

- Neste ambiente do terminal não havia interpretador Python disponível, então eu consegui preparar todo o código, mas não regenerar localmente o novo `artifacts/model.pkl`.
- Antes de subir a API ou publicar o repositório final, execute `python train_model.py` e `python train_diabetes_model.py` na sua máquina para gerar os arquivos `.pkl` e `.json` reais.
