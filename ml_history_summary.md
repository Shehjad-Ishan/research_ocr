# Past ML and OCR Workflow Summary

Based on a detailed review of 10 prior conversations within Antigravity logs, here is a complete synthesis of your past work regarding model training, datasets, VLMs usage, and evaluation.

## 1. Vision Language Models (VLMs) Evaluated

You primarily experimented with two external OCR models to read Dalton `.pdf` pages (which were broken into 25-page chunks) and extracted images:

*   **DeepSeek-OCR-2 (`deepseek-ai/DeepSeek-OCR`)**:
    *   **Variants used**: You attempted to run a 4-bit quantized version (`Jalea96/DeepSeek-OCR-bnb-4bit-NF4`) and an FP8 version (`richarddavison/DeepSeek-OCR-2-FP8`).
    *   **Performance & Issues**: 
        *   The base model running in `bfloat16` resulted in CUDA Out-Of-Memory (OOM) errors on your RTX 3050 8GB GPU. It needed around 730MB more VRAM.
        *   The 4-bit quantization loaded into memory (taking ~2.11GB VRAM) but crashed with `dtype` incompatibilities intrinsic to the model's custom code. 
        *   The FP8 version caused compatibility conflicts with the `transformers` library framework.
        *   You faced severe backend dependency headaches (like `transformers` 4.x vs 5.x) dropping `LlamaFlashAttention2`, leading you to downgrade to version `4.46.3`.
        *   Additionally, the model was hallucinating severely (getting stuck in infinite text generation loops) when running `batch_ocr.py`. You addressed this by limiting `max_new_tokens` and adding `repetition_penalty`, `temperature`, `top_p`, and `do_sample`.
*   **Surya OCR**:
    *   **Usage**: Used for text line detection on Dalton scan images.
    *   **Performance**: While the installation and execution completed smoothly, it initially failed to identify actual text blocks in your test image (it plotted 0 bounding boxes).

## 2. Dataset Construction & Preprocessing

You actively built and structured datasets for a couple of line and word-level models.

*   **Dalil Line Segmentation Dataset**:
    *   You constructed an active learning pipeline mapping ~200+ line annotations across 12 source images initially mapped using a UI tool (`dalil_preprocess.py`), supporting bounding box adjustment.
    *   The `prepare_dataset.py` split these annotations into YOLO format using an 80/20 train/validation split (10 train vs 2 validation imgs).
    *   `predict_and_preannotate.py`: Used to run inference on fresh dataset pages to give pre-filled annotations, which you then hand-corrected and re-fed into active learning.
*   **BN-HTRd (Mendeley Benchmark) & Synthetic Fonts**:
    *   Used for GraDeT-HTR base training. You converted the labels using a tool that filtered out (skipped) 5-6% of data where image pairs didn't perfectly map to line GTs.
    *   You prepared synthetic images using popular `ttf` fonts (Kalpurush, SolaimanLipi) up to 100,000 artificial iterations to bridge the accuracy gap, ensuring higher generalization.
*   **Word Pair Segmentation (`segment_pairs.py`)**:
    *   You built a script to pre-process "odd vs even" pages (handwritten records).
    *   It cleanly sliced off 20% from the top and 10% from the bottom of hand-written images, fed them to BN_DRISHTI to generate bounding boxes, and cross-referenced lines/word count mismatchings.

## 3. GraDeT-HTR and YOLOv5 Model Training

*   **YOLOv5 Line Segmentation**:
    *   Trained interactively starting from your few pre-annotated Dalil labels targeting `dalil_line_model_v3`.
*   **GraDeT-HTR Training Pipeline**:
    *   **Pre-training**: Trained initially on the 100k generated synthetic Bengali images (for roughly 10-20 epochs) to provide robustness.
    *   **Fine-tuning**: Fine-tuned carefully on the BN-HTRd dataset for up to 50 Epochs (`batch_size=16`, `lr=1e-4`), pulling back to `batch=8` during immediate OOM situations on the RTX 3050.
    *   **Training Bottlenecks**: You successfully utilized checkpoints to pause and unpause training. Time cost hit hard initially on `torch.compile()` optimizations. 

## 4. Inference Results and Outcome

*   **GraDeT-HTR Text Generation Accuracy**: 
    *   On the clean validation splits of BN-HTRd, the model achieved roughly **~94%** validation accuracy.
    *   On your handwritten Dalil images, you utilized `--segment_only` locally, generating segment splits for further fine-tuning mapping (`labels.csv` fine-tuning logic).
    *   **Inference run completed on `1_2.jpg` (`inference_with_llm.py`)**: Operated with DTrOCR extraction coupled with a final **rule-based vocabulary post-correction**. It took a swift ~25.9 seconds.
    *   **Extracted output**: The actual text from `1_2.jpg` (e.g., "উপজেলা জয়দেবপুর এওয়াজ পরিবর্তন দলিল...") was extracted successfully and correctly transcribed.

## Overall Takeaways

Your previous work is a strong testament to navigating an 8GB GPU limitation. You consistently migrated from large open-ended VLMs (Deepseek) with inherent dtype conflicts towards precision-trained custom pipelines (GraDeT-HTR via YOLOv5 bounding boxes followed by DTrOCR text extractors) which consistently hit 90%+ correct character recognitions when augmented with standard vocabulary constraints.
