# dsc180a-steering-llms
Repo for DSC 180A Fall 2026 Quarter 1 project

## For Emotion Data and Vectors:
Navigate to `/emotion_vector_pipeline` and peruse the `README.md` file in it.

## For Emotion Vector Geometry (cosine similarity, PCA, layer stability):
Navigate to `/emotion_geometry` and peruse the `README.md` file in it. It uses the saved vectors from
`/emotion_vector_pipeline` and needs no GPU. After placing the extraction archive (see that README):

```bash
cd emotion_geometry
pip install -r requirements.txt
python geometry.py            # writes figures/fig1–fig6 and results/summary.txt
```

AI use for this folder: Claude made small edits to `geometry.py` and wrote its README. See `emotion_geometry/README.md` and `AI_USE.md`.

---

## For Code Checkpoint: Code lies in the playground.ipynb file.

## AI and human contributions
Claude Opus 5.5 was used to explain the paper and its methods, plan the experiment design,
and outline code step by step. All code in this repo was written by hand by the team.
Each step was tested by running it and checking its outputs against expected values
(see AI_USE.md for prompts and tests).

## For Code Checkpoint: Data Generation Code lies in data_generation_pilot.ipynb file.

## AI and human contributions
Codex (GPT-6.1 Sol & GPT-6 Astra) was used to draft an implementation design for generating story data using Ollama Qwen 3-4B
and outline code step by step. Each step was tested by the team by running it and checking its outputs against expected values.
(see AI_USE.md).

