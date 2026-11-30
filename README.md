# 🩺 Medical Chatbot with LLMs, LangChain, Pinecone, Flask & AWS

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-3.1.1-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.26-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![NVIDIA Nemotron](https://img.shields.io/badge/NVIDIA-Nemotron_3.5-76B900?logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-000000?logo=pinecone&logoColor=white)](https://www.pinecone.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![AWS CI/CD](https://img.shields.io/badge/AWS-ECR_%26_EC2_CI%2FCD-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

An end-to-end **Retrieval-Augmented Generation (RAG) Medical Chatbot** built with **LangChain**, **NVIDIA Nemotron**, **Pinecone**, and **Flask**, featuring a clean web interface, Docker containerization, and automated **CI/CD deployment to AWS EC2 via Amazon ECR and GitHub Actions**.

The chatbot answers medical questions in clear, plain-language summaries grounded in authoritative medical reference PDFs stored as dense vector embeddings in Pinecone.

> [!WARNING]
> **Medical Disclaimer:** This application is intended for informational and educational purposes only. It does **not** provide medical diagnosis or treatment advice—always consult a qualified healthcare professional for medical concerns.

---

## 📋 Table of Contents

- [Key Features](#-key-features)
- [Architecture & Workflows](#-architecture--workflows)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started (Local Setup)](#-getting-started-local-setup)
- [Run Locally with Docker](#-run-locally-with-docker)
- [API Usage & Example Questions](#-api-usage--example-questions)
- [AWS CI/CD Deployment with GitHub Actions](#-aws-cicd-deployment-with-github-actions)
- [Future Improvements](#-future-improvements)
- [Acknowledgements](#-acknowledgements)
- [License](#-license)

---

## ✨ Key Features

- **Grounded Medical RAG Pipeline:** Retrieves the top 5 most relevant context chunks from Pinecone before generating responses, minimizing hallucinations and instructing the model to say it does not know if the answer is missing from context.
- **NVIDIA Nemotron Models:** Powered by `nvidia/nemotron-3.5-embed-1b` (2048-dimensional embeddings) for semantic retrieval and `nvidia/nemotron-3.5-super-vl-120b-a12b` for concise 3–4 sentence plain-language answers.
- **Smart Token-Aware Chunking:** Splits medical PDFs using `cl100k_base` token boundaries (`400` tokens per chunk, `60` token overlap, minimum `50` characters) with deterministic MD5 `chunk_id` hashes to avoid duplicate vectors on re-indexing.
- **Production-Ready Flask Backend:** Thread-safe lazy initialization and caching of the RAG chain (`threading.Lock`), request payload validation (up to `2000` characters), and structured JSON error handling.
- **Modern Responsive Chat UI:** Built with HTML, CSS, and vanilla JavaScript featuring clickable sample question chips, auto-resizing input, typing indicator, bold/bullet rendering, one-click response copy, and a **New Chat** reset button.
- **Automated AWS CI/CD:** Pushes on `main` trigger GitHub Actions to build a Docker image, push it to **Amazon ECR**, and deploy it onto an **AWS EC2** Ubuntu self-hosted runner.

---

## 🏗️ Architecture & Workflows

### 1. RAG Question-Answering Flow

```mermaid
flowchart LR
    A["User Question (Web UI / POST /chat)"] --> B["Flask API (app.py :8080)"]
    B --> C["NVIDIA Embeddings (nemotron-3.5-embed-1b)"]
    C --> D[("Pinecone Vector DB (medicalbot-nemotron)")]
    D --> E["Top-5 Context Chunks (Cosine Similarity)"]
    E --> F["NVIDIA Chat LLM (nemotron-3.5-super-vl-120b-a12b)"]
    F --> G["Plain-Language Summary (3-4 Sentences)"]
```

### 2. Knowledge Base & Vector Indexing Pipeline

| Stage | Implementation | Details |
| :--- | :--- | :--- |
| **Source Documents** | `data/*.pdf` | `Medical_book.pdf` (*Gale Encyclopedia of Medicine, 2nd Ed.*) & `rcsi-handbook-of-clinical-medicine-sile-kelly-brian-creaner-eds-3656.pdf` (`1,211` pages total) |
| **Metadata Cleanup** | `filter_to_minimal_docs` (`src/helper.py`) | Retains only the `source` metadata key and page text |
| **Text Chunking** | `text_split` (`src/helper.py`) | `RecursiveCharacterTextSplitter` (`cl100k_base`, `chunk_tokens=400`, `overlap_tokens=60`, `min_chars=50`) -> `2,885` chunks with MD5 `chunk_id`s |
| **Embeddings** | `download_embeddings` (`src/helper.py`) | `NVIDIAEmbeddings(model="nvidia/nemotron-3.5-embed-1b", truncate="END")` -> `2048`-dim vectors |
| **Vector Store** | Pinecone Serverless (`reasearch/trials.ipynb`) | Index `medicalbot-nemotron` (`dimension=2048`, `metric="cosine"`, `cloud="aws"`, `region="us-east-1"`, `2,825` unique vectors) |

### 3. AWS CI/CD Deployment Pipeline

```mermaid
flowchart LR
    A["Push to main Branch"] --> B["Continuous Integration (ubuntu-latest)"]
    B --> C["Build Docker Image (python:3.10-slim)"]
    C --> D["Push :latest Image to Amazon ECR"]
    D --> E["Continuous Deployment (EC2 self-hosted)"]
    E --> F["Pull Latest Image from Amazon ECR"]
    F --> G["Replace & Run Container medicalbot (:8080)"]
```

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3.10 |
| **Web Framework** | Flask (`3.1.1`) |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (`Plus Jakarta Sans` UI) |
| **LLM & Embeddings** | NVIDIA AI Endpoints (`langchain-nvidia-ai-endpoints==0.3.19`) — `nvidia/nemotron-3.5-super-vl-120b-a12b` & `nvidia/nemotron-3.5-embed-1b` |
| **RAG Orchestration** | LangChain (`0.3.26`), `langchain-core` (`0.3.83`), `langchain-community` (`0.3.26`), `pypdf` (`5.6.1`) |
| **Vector Database** | Pinecone (`langchain-pinecone==0.2.8`) |
| **Containerization** | Docker (`python:3.10-slim`) |
| **Cloud & CI/CD** | AWS EC2 (Ubuntu), Amazon ECR, AWS IAM, GitHub Actions |

---

## 📂 Project Structure

```text
Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS/
├── .github/
│   └── workflows/
│       └── cicd.yaml              # GitHub Actions CI/CD workflow (ECR build + EC2 deploy)
├── data/
│   ├── Medical_book.pdf
│   └── rcsi-handbook-of-clinical-medicine-sile-kelly-brian-creaner-eds-3656.pdf
├── reasearch/
│   └── trials.ipynb               # Experimentation & Nemotron Pinecone indexing notebook
├── src/
│   ├── __init__.py
│   ├── helper.py                  # PDF loading, token chunking, NVIDIA embeddings & LLM loader
│   └── prompt.py                  # Grounded medical assistant system prompt
├── static/
│   ├── script.js                  # Frontend chat interactions, Markdown/list formatting & copy action
│   └── style.css                  # Responsive medical-themed styling
├── templates/
│   └── index.html                 # Web chat interface with sample question chips
├── .dockerignore
├── .gitignore
├── app.py                         # Flask server & /chat RAG endpoint
├── Dockerfile                     # Container build definition (exposes port 8080)
├── LICENSE                        # Apache License 2.0
├── README.md
├── requirements.txt               # Project dependencies
├── setup.py                       # Editable local package configuration (medical_chatbot)
├── store_index.py                 # Standalone indexing script template
└── template.sh                    # Initial project scaffolding script
```

---

## 🚀 Getting Started (Local Setup)

### Prerequisites

- **Python 3.10** (or [Conda](https://docs.conda.io/en/latest/))
- **Pinecone API Key** — [app.pinecone.io](https://app.pinecone.io)
- **NVIDIA API Key** — [build.nvidia.com](https://build.nvidia.com)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Jigil-ak/Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS.git
cd Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS
```

### Step 2: Create and Activate a Conda Environment

```bash
conda create -n medibot python=3.10 -y
conda activate medibot
```

*(Alternatively, with standard `venv`: `python -m venv .venv` and activate it.)*

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> [!NOTE]
> `requirements.txt` includes `-e .`, which installs the local `src` package via `setup.py`.

### Step 4: Configure Environment Variables

Create a `.env` file in the root directory and add your credentials:

```env
PINECONE_API_KEY="your_pinecone_api_key_here"
NVIDIA_API_KEY="your_nvidia_api_key_here"

# Optional overrides (defaults shown)
# PINECONE_INDEX_NAME="medicalbot-nemotron"
# PORT=8080
```

### Step 5: Prepare the Vector Database

Before running the chatbot for the first time, create the Pinecone serverless index (`medicalbot-nemotron`, `dimension=2048`, `metric="cosine"`) and upsert the chunked embeddings from `data/*.pdf`.

This step:
1. Loads the PDF medical books from `data/`
2. Strips metadata down to `source`
3. Splits pages into 400-token chunks with deterministic MD5 `chunk_id`s
4. Generates 2048-dimensional embeddings via `nvidia/nemotron-3.5-embed-1b`
5. Upserts the vectors into Pinecone

> [!IMPORTANT]
> The active 2048-dimensional `medicalbot-nemotron` ingestion pipeline lives in [`reasearch/trials.ipynb`](reasearch/trials.ipynb) (Cells 11–26). Note that [`store_index.py`](store_index.py) currently retains an earlier 384-dimensional `"medical-chatbot"` draft with mismatched imports/variables, so use `reasearch/trials.ipynb` (or update `store_index.py` to match `src/helper.py` and `dimension=2048`) when building a fresh index.

### Step 6: Run the Flask Application

```bash
python app.py
```

### Step 7: Open the Chatbot

Once the server starts, open your browser and visit:

```text
http://localhost:8080
```

---

## 🐳 Run Locally with Docker

You can also build and run the exact production container locally:

```bash
docker build -t medicalbot .
docker run -d --name medicalbot --env-file .env -p 8080:8080 medicalbot
```

Then open `http://localhost:8080`.

---

## 💬 API Usage & Example Questions

### Endpoints

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web chat interface (`templates/index.html`) |
| `POST` | `/chat` | Accepts `{"message": "<question>"}` (max 2,000 chars) and returns `{"response": "<answer>"}` |

### `curl` Example

```bash
curl -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the symptoms of diabetes?"}'
```

### Example Questions to Try

- *What are the symptoms of diabetes?*
- *How is high blood pressure treated?*
- *What is acne?*
- *What is the first-line treatment for community acquired pneumonia?*
- *What causes hypertension?*
- *How is heart disease treated?*

---

## ☁️ AWS CI/CD Deployment with GitHub Actions

This repository includes [`.github/workflows/cicd.yaml`](.github/workflows/cicd.yaml) to automatically build, push, and deploy the Docker container whenever code is pushed to `main`.

### How the Pipeline Works

1. **Continuous Integration (`ubuntu-latest`):** Checks out the repo, authenticates with AWS, logs into Amazon ECR, builds the Docker image, and pushes `:latest` to your ECR repository.
2. **Continuous Deployment (`self-hosted` EC2 runner):** Pulls the latest ECR image, stops/removes any existing container on port `8080` or named `medicalbot`, and starts the updated container with `--restart unless-stopped` and injected secrets.

### Step-by-Step AWS & GitHub Setup

#### 1. Login to the AWS Console
Sign in to your AWS account at [console.aws.amazon.com](https://console.aws.amazon.com/).

#### 2. Create an IAM User for Deployment
Create a dedicated IAM user (e.g., `github-cicd-user`) with programmatic access (Access Key & Secret Access Key) and attach the following managed policies:
- `AmazonEC2ContainerRegistryFullAccess` — allows pushing/pulling Docker images in **Amazon ECR**
- `AmazonEC2FullAccess` — allows managing **EC2** virtual machines

#### 3. Create an Amazon ECR Repository
1. Open **Amazon ECR** in your chosen region (e.g., `ap-southeast-2`).
2. Create a private repository named `medicalbot`.
3. Copy and save the repository URI, for example:
   ```text
   277222718408.dkr.ecr.ap-southeast-2.amazonaws.com/medicalbot
   ```
   *(Your `ECR_REPO` secret will be `medicalbot`, and `AWS_DEFAULT_REGION` will match your ECR region, e.g. `ap-southeast-2`.)*

#### 4. Launch an EC2 Instance (Ubuntu)
1. Go to **EC2 -> Launch Instance** and select an **Ubuntu** AMI (e.g., Ubuntu Server 22.04/24.04 LTS).
2. Configure the Security Group to allow inbound traffic on:
   - **SSH (Port 22)** for administration
   - **Custom TCP (Port 8080)** from `0.0.0.0/0` (or your desired CIDR) to serve the Flask chatbot

#### 5. Connect to EC2 and Install Docker
SSH into your Ubuntu EC2 instance and run:

```bash
# Optional system update
sudo apt-get update -y
sudo apt-get upgrade -y

# Required: install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker ubuntu
newgrp docker
```

#### 6. Configure EC2 as a GitHub Self-Hosted Runner
1. On GitHub, open your repository and go to:
   **Settings -> Actions -> Runners -> New self-hosted runner**
2. Select **Linux** (and `x64` or `ARM64` matching your EC2 architecture).
3. Run each provided download, configure, and start command on the EC2 instance one by one.

> [!TIP]
> To keep the GitHub runner active after closing your SSH session, install it as a systemd service:
> ```bash
> sudo ./svc.sh install
> sudo ./svc.sh start
> ```

#### 7. Add GitHub Repository Secrets
Go to **Settings -> Secrets and variables -> Actions -> New repository secret** and add all six secrets required by [`.github/workflows/cicd.yaml`](.github/workflows/cicd.yaml):

| Secret Name | Description |
| :--- | :--- |
| `AWS_ACCESS_KEY_ID` | IAM user access key ID |
| `AWS_SECRET_ACCESS_KEY` | IAM user secret access key |
| `AWS_DEFAULT_REGION` | AWS region of your ECR repository (e.g., `ap-southeast-2`) |
| `ECR_REPO` | ECR repository name (e.g., `medicalbot`) |
| `PINECONE_API_KEY` | Your Pinecone API key |
| `NVIDIA_API_KEY` | Your NVIDIA AI Endpoints API key |

Once configured, any push to `main` triggers the workflow and serves the chatbot at `http://<EC2-PUBLIC-IP>:8080`.

---

## 🔮 Future Improvements

- Update `store_index.py` to match the 2048-dim `nvidia/nemotron-3.5-embed-1b` + `medicalbot-nemotron` ingestion pipeline from `reasearch/trials.ipynb`
- Display source document/page citations alongside chatbot responses
- Add multi-turn conversational memory across follow-up questions
- Add automated unit and integration tests for `/chat` and RAG retrieval
- Configure Nginx + HTTPS (TLS) in front of port `8080` on EC2

---

## 🙏 Acknowledgements

- Built using [`entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS`](https://github.com/entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS) as the foundational reference architecture, customized and upgraded with NVIDIA Nemotron embeddings & LLM, an enhanced frontend UI, additional clinical medicine handbook data, and automated AWS CI/CD.

---

## 📄 License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
