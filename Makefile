# Variables environnement virtuel et outils Python
VENV_NAME = venv
PYTHON = $(VENV_NAME)/bin/python
PIP = $(VENV_NAME)/bin/pip
FLAKE8 = $(VENV_NAME)/bin/flake8
BLACK = $(VENV_NAME)/bin/black
PYTEST = $(VENV_NAME)/bin/pytest
UVICORN = $(VENV_NAME)/bin/uvicorn

# Chemins des datasets
TRAIN_PATH = /home/leila/Projet_mlops_Leila/dataset/Training
TEST_PATH = /home/leila/Projet_mlops_Leila/dataset/Testing

# Étape 1: Installer les dépendances
install:
	@echo "Création de l'environnement virtuel..."
	python3 -m venv $(VENV_NAME)
	@echo "Activation et installation des dépendances..."
	. $(VENV_NAME)/bin/activate && $(PIP) install --upgrade pip && $(PIP) install -r requirements.txt python-multipart

# Étape 2: Vérification du code et formatage
lint:
	@echo "Vérification et formatage du code..."
	$(FLAKE8) . --exclude=$(VENV_NAME)
	$(BLACK) . --exclude=$(VENV_NAME)

# Étape 3: Préparer les données (optionnel, selon ton main.py)
prepare-data:
	@echo "Préparation des données..."
	# $(PYTHON) main.py --action prepare --dataset_path $(TRAIN_PATH)

# Étape 4: Entraîner le modèle
train-model:
	@echo "Entraînement du modèle..."
	$(PYTHON) main.py --action train --dataset_path $(TRAIN_PATH)

# Étape 5: Évaluer le modèle
evaluate-model:
	@echo "Évaluation du modèle..."
	$(PYTHON) main.py --action evaluate --dataset_path $(TEST_PATH)

# Étape 6: Exécuter les tests unitaires
test:
	@echo "Exécution des tests..."
	$(PYTEST)

# Étape 7: Vérifier que le modèle est bien disponible
check-model:
	@test -f logistic_model.pkl || (echo "❌ Modèle logistic_model.pkl introuvable. Veuillez exécuter 'make train-model'." && exit 1)

# Étape 8: Démarrer l'API FastAPI
start-api: check-model
	@echo "✅ Lancement de l'API sur http://127.0.0.1:8000/docs ..."
	$(UVICORN) app:app --reload

# Étape 9: Commande par défaut (toutes les étapes)
all: install lint train-model evaluate-model test

# -------------------- PARTIE DOCKER --------------------

DOCKER_IMAGE=leila_mouissaoui_ds1_mlops
DOCKER_USERNAME=leilamouissaoui
DOCKER_CONTAINER=leila_mlops_container

docker-build:
	@echo "Construction de l'image Docker..."
	docker build -t $(DOCKER_IMAGE) .

docker-run:
	@echo "Démarrage du conteneur Docker..."
	-docker rm -f $(DOCKER_CONTAINER)
	docker run -d -p 8000:8000 --name $(DOCKER_CONTAINER) $(DOCKER_IMAGE)

docker-login:
	docker login

docker-tag:
	docker tag $(DOCKER_IMAGE) $(DOCKER_USERNAME)/$(DOCKER_IMAGE):latest

docker-push: docker-tag
	docker push $(DOCKER_USERNAME)/$(DOCKER_IMAGE):latest

docker-clean:
	-docker rm -f $(DOCKER_CONTAINER)

docker-deploy: docker-build docker-run

# -------------------- PARTIE MONITORING --------------------

mlflow-ui:
	@echo "Démarrage du serveur MLflow..."
	$(PYTHON) -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000

monitoring:
	@echo "Démarrage de la stack Elasticsearch + Kibana..."
	docker compose up -d
