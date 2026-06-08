<div align="center">
  <h1>🏦 BankCheckNLP</h1>
  <p><strong>ICS472 Term Project: Cross-Modal Verification for Arabic Bank-Check Recognition</strong></p>
</div>

## 📖 Overview

**BankCheckNLP** was developed as a term project for the ICS472 (Natural Language Processing) course. It is an experimental pipeline designed to extract and verify information from Arabic bank checks. Operating in a highly constrained regime (trained on a custom dataset of just **1,528 samples**), this project explores an **integer-conditioned cross-modal reranking** approach to improve Arabic handwritten text recognition, addressing the challenge of limited data.

By leveraging the grammatical structure of Arabic numerals and performing forced alignment over CTC logits, the pipeline forces consensus between the easily readable "courtesy amount" (digits) and the highly complex "legal amount" (Arabic cursive text).

## ✨ Key Highlights

- **Custom Data-Starved Regime**: Explores training behavior and model limitations when using only 1,528 handwritten training samples.
- **Cross-Modal Reranker**: Introduces a verification step that maps extracted courtesy integers to valid Arabic legal string candidates using a custom grammar parser.
- **Performance Improvement**: Improved Legal Amount Exact Match (EM) accuracy from `1.67%` to `32.2%` through grammar-conditioned CTC forced alignment, without requiring additional training data.

## 🏗 Architecture

The pipeline is split into four sequential components:

```mermaid
graph TD
    A[Raw Bank Check Image] --> B[Part A: DocLayout-YOLO]
    B -->|Bounding Boxes| C{Crop Extraction}
    C -->|Courtesy Amount Image| D[Part B: CRNN + CTC]
    C -->|Legal Amount Image| E[Part C: CRNN + CTC]
    
    D -->|Extracted Integer| F[Part D: Number Grammar Generator]
    F -->|Candidate Arabic Strings| G[Forced Alignment Scorer]
    E -->|CTC Logits| G
    
    G -->|Highest Scoring Candidate| H((Final Verified Amount))
    
    classDef model fill:#2b313e,stroke:#00a6ed,stroke-width:2px,color:#fff;
    class B,D,E model;
```

### 🔍 Part A: Detection (DocLayout-YOLO)
A customized YOLO-based document layout analysis model trained specifically to detect bounding boxes for the "Courtesy Amount" (the numerical box) and the "Legal Amount" (the written text line). 

### 🔢 Part B: Courtesy Digit Recognition (CRNN + CTC)
A standard Convolutional Recurrent Neural Network (CRNN) with a Connectionist Temporal Classification (CTC) loss used to read the numerical courtesy amount. Digits are relatively constrained and easier to recognize than full cursive text.

### ✍️ Part C: Legal Text Recognition (CRNN + CTC)
A parallel CRNN+CTC model aimed at reading the cursive Arabic handwriting in the legal amount field. Due to the morphological complexity of Arabic handwriting, overlapping ligatures, and the extremely small dataset, the base unconstrained predictions of this model are highly noisy.

### 🧠 Part D: Cross-Modal Verification Reranker (The NLP Core)
The core innovation of the pipeline. It works as follows:
1. **Grammar Expansion**: Takes the integer extracted in Part B and feeds it through a custom Arabic Number Grammar module. This generates a list of valid morphological variations, phonetic spellings, and allowable lexical variants for that specific number in Arabic.
2. **Forced Alignment**: Takes these text candidates and scores them directly against the **un-decoded CTC probability matrix (logits)** outputted by Part C.
3. **Verification**: The candidate with the highest forced-alignment probability is selected. This effectively resolves the ambiguity of the Arabic handwriting by conditioning it on the high-confidence integer extracted in Part B.

## 📊 Experimental Results

The table below summarizes our evaluation metrics on the held-out test set:

| Module | Metric | Score | Notes |
| :--- | :--- | :--- | :--- |
| **Part A: Detection** | Mean IoU | **0.836** | Accurate layout extraction. |
| **Part B: Courtesy Amount** | Exact Match (EM) | **84.0%** | Provides the reliable integer constraint. |
| **Part C: Legal Amount (Base)** | Exact Match (EM) | `1.67%` | Poor baseline performance due to severe data limitations. |
| **Part D: Legal Amount (Reranked)**| Exact Match (EM) | **32.2%** | Demonstrates the utility of integer-conditioning on data-starved models. |

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- PyTorch 2.0+
- CUDA-compatible GPU (Recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/BankCheckNLP.git
cd BankCheckNLP

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Usage

To run the full end-to-end inference pipeline on a sample image:

```python
from pipeline import BankCheckPipeline

# Initialize the pipeline with pre-trained weights
model = BankCheckPipeline(
    yolo_weights="weights/part_a_yolo.pt",
    courtesy_weights="weights/part_b_crnn.pt",
    legal_weights="weights/part_c_crnn.pt"
)

# Run inference
results = model.process("data/sample_check.jpg")

print(f"Detected Integer: {results.courtesy_integer}")
print(f"Verified Arabic Text: {results.verified_legal_text}")
print(f"Confidence Score: {results.alignment_score:.4f}")
```

## 📝 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
