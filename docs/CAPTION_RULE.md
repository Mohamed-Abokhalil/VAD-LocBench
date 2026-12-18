# Caption rule for the UCF-Crime validation labels

Verbatim from the `_doc` field of `data/annotations/ucf/val_caption_labels.json` (and `test_caption_labels.json`, used only to measure agreement with the official test annotation):

> Validation-only anomaly-interval labels for the 94 anomalous UCF-Crime VALIDATION videos (held-out TRAINING videos). Source: UCA (CVPR'24) captions with timestamps. Each listed index marks a caption that describes the anomalous act of the video's class itself (violence / forcible arrest / setting or ongoing fire / explosion / collision / forced entry or taking or concealing goods / damaging property). Preparation, bystanders, aftermath and verbal-only conflict are NOT marked. Labels were assigned by the authoring agent (LLM) reading only the caption text and the video class, without access to any video frames or test data. Used ONLY for model selection / early stopping; never as a training target. Created 2026-12-02.
