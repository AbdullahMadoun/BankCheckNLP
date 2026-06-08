<div align="center">
  <h1>🏦 BankCheckNLP</h1>
  <p><strong>ICS472 Term Project: Cross-Modal Verification for Arabic Bank-Check Recognition</strong></p>
</div>

## 📖 Overview

**Disclaimer: In all honesty, this is a student experiment and a lot of the codebase was "vibecoded".**

This repository contains the code for our ICS472 (Natural Language Processing) term project. It is an experimental pipeline that tries to read Arabic bank checks using an extremely limited dataset (just 1,528 samples).

To get around the lack of data, we used a trick: we extract the easy-to-read numbers (courtesy amount), use a custom Arabic number grammar to generate possible word spellings, and use CTC forced-alignment to pick the most likely spelling from the hard-to-read handwritten cursive (legal amount).

## ✨ Key Highlights

- **Data-Starved Regime**: We only had 1,528 training samples, so standard handwriting recognition failed heavily.
- **Cross-Modal Trick**: Instead of trying to read the Arabic text directly, we used the extracted numbers to constrain and verify the text prediction.
- **Results**: Accuracy jumped from `1.67%` to `32.2%`. It's still low in absolute terms, but it demonstrates that the integer-conditioning trick actually helps.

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
