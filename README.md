# QI-DL-IDS: Quantum-Inspired Deep Learning for Network Intrusion Detection

## Research Paper

**Quantum-Inspired Angle Encoding with a Hybrid Residual MLP–CNN–Attention Network for Network Intrusion Detection: A Benchmark Study on CICIDS2018**

### Authors

1. **Munsifa Firdaus Khan Barbhuyan*** – Department of Information Technology, Assam Skill University, Mangaldai, Assam, India.
2. Aanjankumar Sureshkumar – School of Computing Science and Engineering, VIT Bhopal University, India.
3. Asmita Ray – Swami Vivekananda Institute of Science & Technology, Kolkata, India.
4. Amit Kumar Roy – Department of Computer Science, Assam University, Silchar, Assam, India.

*Corresponding Author: Munsifa Firdaus Khan Barbhuyan (munsifa@asu.ac.in)*

## Abstract

This study presents QI-DL-IDS, a classical deep-learning-based network intrusion detection framework incorporating Quantum-Inspired Angle Encoding (QIAE) and a hybrid Residual MLP–CNN–Attention architecture.

The proposed framework transforms 78 original network-flow features into 142-dimensional representations using a fixed random Gaussian projection followed by cosine and sine mappings. The encoded features are processed through three parallel branches:

- Residual Multi-Layer Perceptron (MLP) with Layer Normalization and GELU activation.
- One-dimensional Convolutional Neural Network (1-D CNN) with Squeeze-and-Excitation attention.
- Feature-group Multi-Head Self-Attention network.

The framework is evaluated using a simplified three-class version of the CICIDS2018 dataset, comprising Benign, FTP-BruteForce, and SSH-BruteForce traffic.

On the reported stratified test split, the model achieves 99.98% accuracy, a weighted F1-score of 0.9998, a macro F1-score of 0.9878, and an MCC of 0.9996. The study also reports five-fold stratified cross-validation results.

The findings are limited to the specified experimental setting and do not establish quantum resilience, adversarial robustness, or superiority over competing approaches under duplicate-controlled or grouped evaluation protocols.

## Key Features

- Quantum-Inspired Angle Encoding (QIAE).
- Hybrid Residual MLP–CNN–Attention architecture.
- Squeeze-and-Excitation attention mechanism.
- Multi-Head Self-Attention.
- Network intrusion classification using CICIDS2018.
- Evaluation using accuracy, precision, recall, F1-score, and Matthews Correlation Coefficient (MCC).

## Dataset

**CICIDS2018**

The experiments use a simplified three-class version of the dataset:

- Benign
- FTP-BruteForce
- SSH-BruteForce

Dataset reference: Canadian Institute for Cybersecurity, CICIDS2018.

## Experimental Results

| Metric | Reported Result |
|---|---:|
| Test Accuracy | 99.98% |
| Weighted F1-score | 0.9998 |
| Macro F1-score | 0.9878 |
| Matthews Correlation Coefficient | 0.9996 |
| Five-fold Stratified CV Accuracy | 0.9998 ± 0.0001 |

**Note:** These results correspond to the reported experimental split and should be interpreted in light of the dataset composition and evaluation limitations discussed in the paper.

## Repository Contents

The repository will contain the implementation, experimental scripts, supplementary materials, and relevant documentation associated with the QI-DL-IDS framework.

## Limitations

This study does not evaluate quantum resilience, adversarial robustness, post-quantum traffic, or the performance of the proposed model under duplicate-controlled or grouped data splits. Further validation is required to establish generalizability.

## Citation

If you use this implementation in your research, please cite the corresponding research paper.

**Paper title:** Quantum-Inspired Angle Encoding with a Hybrid Residual MLP–CNN–Attention Network for Network Intrusion Detection: A Benchmark Study on CICIDS2018.

*Publication details and DOI will be added once available.*


---

**Corresponding Author:** Dr. Munsifa Firdaus Khan Barbhuyan  
Assistant Professor, Department of Information Technology  
Assam Skill University, Mangaldai, Assam, India.
