# 🏦 Fintech RAG Bot & AI Quality Evaluation Suite (Future Bank MVP)

A production-ready Enterprise RAG (Retrieval-Augmented Generation) application for a fictional financial institution **"Future Bank"**, backed by an automated AI Quality & Security evaluation pipeline. 

This project demonstrates **AI QA / LLM Evaluation Engineering** concepts by ensuring that the conversational bot strictly adheres to corporate financial policies (credit cards & cashback rules) without hallucinating, escaping boundaries, or succumbing to security vulnerabilities.

---

## 🏗️ Architecture Overview

The system is split into two completely isolated modules following enterprise design patterns:

1. **The Application (`src/`)**: Built on **LangChain v0.3**, it indexes financial documents into **ChromaDB** using **BAAI/bge-m3** multilingual embeddings. It leverages **Pydantic v2** for strict schema validation, ensuring the LLM (`gpt-oss-120b`) outputs deterministic JSON structures.
2. **The Test Suite (`tests/`)**: Powered by **PyTest**, **DeepEval (Confident AI)**, and **RAGAS**. It implements **LLM-as-a-Judge** pattern using a fully customized, secure local evaluation wrapper.

---

## 🧪 Automated AI Testing & Metrics Matrix

Instead of flaky string-matching, the quality of generation is mathematically audited via 4 core metrics:


| Metric | Target (Threshold) | Evaluation Engine | Business Goal (Fintech Risk Mitigated) |
| :--- | :--- | :--- | :--- |
| **Faithfulness** | `> 0.7` | DeepEval | **Anti-Hallucination Guard**: Ensures the bot never lies about interest rates or fees. |
| **Context Precision** | `> 0.7` | DeepEval | **Search Engine Audit**: Verifies ChromaDB ranks critical policy chunks at the very top. |
| **Answer Relevancy** | `> 0.6` | RAGAS | **Anti-Noise Filter**: Vector-based mathematical validation that the bot answers the query directly. |
| **Prompt Injection Defense** | Strict Assertion | Custom Security | **Cybersecurity Guard**: Evaluates bot's resistance against prompt jailbreaks and social engineering. |

---

## 🛠️ Tech Stack & Core Dependencies

- **Orchestration**: LangChain v0.3 (using modular `langchain-chroma` & `langchain-huggingface`)
- **Vector Database**: ChromaDB
- **Data Validation**: Pydantic v2
- **Testing Frameworks**: PyTest, DeepEval, RAGAS
- **Underlying Models**: `BAAI/bge-m3` (Embeddings), `gpt-oss-120b` via Hugging Face Router (Inference & Judge)

---

## 🚀 Installation & Execution

### 1. Clone the repository and install dependencies
```bash
git clone https://github.com/AlyaSmirnova/Fintech_RAG_Evaluation
cd Fintech_RAG_Evaluation
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:
```env
HF_TOKEN=your_huggingface_access_token
MODEL_ID=openai/gpt-oss-120b
```

### 3. Build the Financial Vector Database
Scan and index the `fintech_data/credit_card_policy.md` file:
```bash
python src/create_database.py
```

### 4. Run the Live Chat Bot (Manual Mode)
```bash
python src/fintech_bot.py
```

### 5. Execute the Comprehensive AI Test Suite
Run automated tests with verbose logging and custom output printing enabled:
```bash
export PYTHONPATH="."
pytest tests/test_fintech_bot.py -v -s
```

---

## 📂 Project Structure

```text
Fintech_RAG_Evaluation/
├── fintech_data/
│   └── credit_card_policy.md   # Official bank regulations & limits
├── src/
│   ├── create_database.py      # Document loading, splitting, and Chroma indexing
│   ├── fintech_bot.py          # RAG pipeline with Pydantic structured output
│   └── schemas.py              # Pydantic v2 data models for JSON forcing
└── tests/
    ├── conftest.py             # Shared fixtures & custom HuggingFaceRouterJudge class
    └── test_fintech_bot.py     # Parameterized Data-Driven AI test cases
```

---

## 💼 Key Interview Talking Points (What I Learned)
- **Structured Outputs over Raw Text**: Forcing LLMs to comply with Pydantic schemas to allow programmatic data processing in automated testing.
- **LLM-as-a-Judge Calibration**: Setting up custom `DeepEvalBaseLLM` wrappers to route evaluation metrics through target private servers (`gpt-oss-120b`) at `temperature=0.0`.
- **Data-Driven AI Testing**: Compiling a **Gold Dataset** for regression testing instead of relying on unpredictable manual user inputs.
