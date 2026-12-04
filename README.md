# A Chest X-Ray Agent with Verified Retrieval and Uncertainty Flagging

M.Tech Computer Vision course project, Department of Information Technology.
**Mani Raushan** and **Aaditya Puranmalka**. Supervisor: **Dr. Dinesh Naik**.

A small, auditable agentic workflow for chest X-rays. It runs pretrained vision tools, retrieves a cited passage from a licensed reference library, writes a short template explanation, checks itself, and then either **answers** or **escalates the case to a radiologist** based on a calibrated confidence. It uses no paid API and no large language model, and every step is written to a JSON audit log.

> **Research demo only. Not a medical device and not for clinical use.**

![Architecture](figures/architecture.png)

## How it works

A LangGraph state graph with six steps and one conditional retry edge:

```
plan -> tools -> retrieve -> explain -> verify --(check fails, max 2 retries)--> retrieve
                                           \
                                            --> decide -> ANSWER or ESCALATE
```

| Step | What it does |
|---|---|
| `plan_step` | Fixed tool plan (rule-based); loads the image |
| `tools_step` | DenseNet-121 (TorchXRayVision) probability for 4 findings; LayerCAM box; MedSAM mask (display only); PSPNet lung mask |
| `retrieve_step` | Top-3 passages from a 26-file corpus (19 StatPearls chapters, 7 PMC reviews) with MiniLM + FAISS |
| `explain_step` | Template: finding + probability + one quoted, cited sentence |
| `verify_step` | Box inside lungs? Evidence covers the finding? Text agrees with the probability? Re-query on evidence/consistency failure |
| `decide_step` | Temperature scaling (T = 1.048); confidence = max(p, 1 - p); answer if confidence >= 0.546, else escalate |

Target: whether **any** of Pneumonia, Effusion, Pneumothorax or Cardiomegaly is present.

## Results (frozen test set, n = 100, one run)

| System | Coverage | Accuracy on answered | AUROC |
|---|---|---|---|
| Classifier alone (answers all) | 1.00 | 0.690 | 0.783 |
| Classifier + same threshold | 0.69 | 0.768 | 0.783 |
| **Agent (full)** | **0.69** | **0.768** (95% CI 0.662-0.864) | 0.783 |

- The agent answered 69 images and escalated 31. Escalated cases were wrong 15 of 31 times, against 31% overall.
- Gain over answering everything: +0.078 (95% CI +0.016 to +0.150).
- **The gain comes from abstention.** The classifier with the same threshold gives identical numbers. In the ablation, removing retrieval or verification changed no decision.
- Retrieval gave a cited source for all 69 positive calls. An explanation audit rated 35 of 69 quotes supported, 34 unsupported and 0 contradicting the finding. All unsupported quotes were for pneumonia and pneumothorax, caused by sentence selection, not retrieval.

The full write-up, with method, equations, ablation, error analysis and limitations, is in [`report/report.pdf`](report/report.pdf); the LaTeX source is in [`report/main.tex`](report/main.tex).

## Repository layout

```
notebooks/
  cxr_agent.ipynb                      main notebook, Phases 0-8 (with outputs)
  extras/
    phase9_10_demo_and_report_numbers.ipynb   Gradio demo + report numbers
    taskA_build_rag_corpus.ipynb               builds the reference corpus from NCBI
    cxr_agent_kaggle_phases0-4.ipynb           Kaggle version of Phases 0-4
data/          train.csv, val.csv, test.csv  (patient-level split, seed 42; image names + labels only)
results/       test results (see below)
figures/       architecture diagram (PNG, Excalidraw), concept figure (draw.io), tool overlays
report/        final report (PDF + LaTeX)
```

## How to run

1. Open `notebooks/cxr_agent.ipynb` in Google Colab (a T4 GPU helps; CPU also works, more slowly).
2. Add a Kaggle API token as a Colab secret named `KAGGLE_API_TOKEN`; the notebook downloads the NIH ChestX-ray14 sample (CC0) from Kaggle.
3. Build the reference corpus once with `notebooks/extras/taskA_build_rag_corpus.ipynb`. It uses free NCBI services and no API key.
4. Run the phases in order. MedSAM weights are downloaded in Task B1 from the official MedSAM release and checked by SHA-256.
5. **Phase 7.5 freezes all settings before the test set is used. Phase 8.1 refuses to run if anything changed.** Do not tune on the test set.

`requirements.txt` lists the packages; the notebook installs them itself.

## What is not in this repository, and why

| Item | Reason | How to get it |
|---|---|---|
| NIH X-ray images (4.2 GB) | Too large | Downloaded by the notebook from Kaggle (`nih-chest-xrays/sample`, CC0) |
| MedSAM checkpoint (375 MB) | Over GitHub's 100 MB file limit | Downloaded by Task B1 from the official MedSAM release |
| Reference corpus and FAISS index | StatPearls is CC BY-NC-ND; adapted copies may not be shared | Rebuilt by `taskA_build_rag_corpus.ipynb` |
| API tokens | Secrets | Your own Kaggle token, stored as a Colab secret |

## Limitations

- Small test set (100 images) with wide confidence intervals.
- NIH labels are mined from report text and are noisy.
- The classifier may have seen NIH images during its own pretraining.
- Confident errors (16 on test) are not caught.
- The audit was done by an AI rater with an author spot-check, not by radiologists.
- Routing is rule-based: an agentic workflow, not an LLM-driven agent.

See Chapter 6 of the report for the full list.

## Built on

TorchXRayVision, LayerCAM (pytorch-grad-cam), MedSAM / Segment Anything, sentence-transformers (all-MiniLM-L6-v2), FAISS, LangGraph, Gradio, StatPearls and PubMed Central open-access reviews. The base papers are MedRAX (ICML 2025), AT-CXR (arXiv 2508.19322) and Agentic Graph RAG for hepatology (Frontiers in Medicine 2025). Full references are in the report.

## Licence

The code is MIT-licensed (see `LICENSE`). Data, model weights and corpus texts keep their own licences and are not included.
